package uci;

import java.io.*;
import java.util.*;
import java.util.concurrent.TimeUnit;

/**
 * Single-file NN 
 * Usage:
 *   java DigitClassifier dataSet1.csv dataSet2.csv [epochs=25] [lr=0.05] [batch=32] [hidden=64] [useKNN=1] [alpha=0.25] [dash=1] [valFrac=0.1]
 */
public class DigitClassifier {

    // ===== constants =====
    static final int NUM_CLASSES = 10;
    static final int DIM = 64;
    static final int DEFAULT_EPOCHS = 25;
    static final double DEFAULT_LR = 0.05;
    static final int DEFAULT_BATCH = 32;
    static final int DEFAULT_H = 64;
    static final int KNN_K = 3;
    static final double DEFAULT_ALPHA = 0.25;
    static final int RNG_SEED = 42;

    // ===== data record =====
    static final class Sample {
        final double[] x; final int y;
        Sample(double[] x, int y){ this.x=x; this.y=y; }
    }

    // ===== CSV loader =====
    static List<Sample> loadCSV(String path) throws IOException {
        ArrayList<Sample> out = new ArrayList<>();
        try (BufferedReader br = new BufferedReader(new FileReader(path))) {
            String line; boolean header = true;
            double observedMax = 16.0;
            ArrayList<int[]> feats = new ArrayList<>();
            ArrayList<Integer> ys = new ArrayList<>();
            while ((line = br.readLine()) != null) {
                if (line.trim().isEmpty()) continue;
                String[] t = line.split(",", -1);
                if (header){ header=false; continue; }
                if (t.length != DIM+1) throw new IllegalArgumentException("Expected 65 columns");
                int[] f = new int[DIM];
                for (int i=0;i<DIM;i++){ int v = Integer.parseInt(t[i].trim()); f[i]=v; if (v>observedMax) observedMax=v; }
                int y = Integer.parseInt(t[DIM].trim());
                feats.add(f); ys.add(y);
            }
            double denom = Math.max(16.0, observedMax);
            for (int i=0;i<feats.size();i++){
                double[] x = new double[DIM];
                for (int j=0;j<DIM;j++) x[j] = feats.get(i)[j] / denom;
                out.add(new Sample(x, ys.get(i)));
            }
        }
        return out;
    }

    // ===== metrics =====
    static int[][] confusionMatrix(int[] yTrue, int[] yPred){
        int[][] cm = new int[NUM_CLASSES][NUM_CLASSES];
        for (int i=0;i<yTrue.length;i++) cm[yTrue[i]][yPred[i]]++;
        return cm;
    }
    static double accuracy(int[] yTrue, int[] yPred){
        int ok=0; for (int i=0;i<yTrue.length;i++) if (yTrue[i]==yPred[i]) ok++;
        return ok/(double)yTrue.length;
    }
    static double macroPrecision(int[][] cm){
        double s=0;
        for (int c=0;c<NUM_CLASSES;c++){
            int tp = cm[c][c], pred=0;
            for (int r=0;r<NUM_CLASSES;r++) pred+=cm[r][c];
            s += pred==0?0.0:tp/(double)pred;
        }
        return s/NUM_CLASSES;
    }
    static String cmToString(int[][] cm){
        StringBuilder sb = new StringBuilder();
        for (int r=0;r<NUM_CLASSES;r++) sb.append(Arrays.toString(cm[r])).append('\n');
        return sb.toString();
    }

    // ===== dashboard (ANSI) =====
    static final class Dashboard {
        final boolean enabled;
        long t0 = System.nanoTime();
        final Deque<String> log = new ArrayDeque<>();
        final ArrayList<Double> trainLossHist = new ArrayList<>();
        final ArrayList<Double> valAccHist = new ArrayList<>();
        final ArrayList<Double> valPrecHist = new ArrayList<>();

        Dashboard(boolean enabled){ this.enabled = enabled; }

        void log(String s){
            if (!enabled) return;
            if (log.size() >= 8) log.pollFirst();
            log.addLast(s);
        }
        void addTrainLoss(double v){ if (enabled) trainLossHist.add(v); }
        void addVal(double acc, double prec){ if (enabled){ valAccHist.add(acc); valPrecHist.add(prec); } }

        void renderHeader(String title){
            if (!enabled) return;
            clear(); moveHome();
            println("┌────────────────────────────────────────────────────────────────────────────┐");
            println("│ " + pad(title, 72) + " │");
            println("└────────────────────────────────────────────────────────────────────────────┘");
        }

        void renderHyperparams(int epochs, double lr, int batch, int hidden, boolean useKNN, double alpha, double valFrac){
            if (!enabled) return;
            println("Hyperparameters:");
            println("  epochs="+epochs+"  lr="+lr+"  batch="+batch+"  hidden="+hidden+
                    "  kNN="+useKNN+"  alpha="+alpha+"  valFrac="+valFrac);
        }

        void renderProgress(int epoch, int epochs, int batchesDone, int batchesTotal){
            if (!enabled) return;
            double efrac = (epoch-1 + batchesDone/(double)batchesTotal) / epochs;
            println("Progress:");
            println("  epoch " + epoch + "/" + epochs + "  batch " + batchesDone + "/" + batchesTotal);
            println("  " + bar(efrac, 60) + String.format("  %3.0f%%", 100*efrac));
        }

        void renderStats(double trainLoss, double valAcc, double valPrec){
            if (!enabled) return;
            println(String.format("Stats:  trainLoss=%.5f   valAcc=%.4f   valMacroPrec=%.4f", trainLoss, valAcc, valPrec));
            println("Mini-plots:");
            println("  loss " + spark(trainLossHist, 50));
            println("  vAcc " + spark(valAccHist, 50));
            println("  vPre " + spark(valPrecHist, 50));
        }

        void renderTiming(){
            if (!enabled) return;
            long dt = System.nanoTime()-t0;
            println("System & Timing:");
            println("  elapsed: " + formatDuration(dt));
        }

        void renderLog(){
            if (!enabled) return;
            println("Event log:");
            for (String s: log) println("  • " + s);
        }

        void renderSectionSeparator(){ if (!enabled) return; println("──────────────────────────────────────────────────────────────────────────────"); }

        static void clear(){ System.out.print("\u001b[2J"); }
        static void moveHome(){ System.out.print("\u001b[H"); }
        static void println(String s){ System.out.println(s); }
        static String pad(String s, int w){ return s.length()>=w ? s.substring(0,w) : s + " ".repeat(w-s.length()); }

        static String bar(double frac, int width){
            frac = Math.max(0, Math.min(1, frac));
            int n = (int)Math.round(frac*width);
            return "[" + "█".repeat(n) + " ".repeat(width-n) + "]";
        }
        static String spark(List<Double> vals, int width){
            if (vals.isEmpty()) return "(no data)";
            int n = Math.min(vals.size(), width);
            double min=Double.POSITIVE_INFINITY, max=Double.NEGATIVE_INFINITY;
            for (int i=vals.size()-n;i<vals.size();i++){ double v=vals.get(i); if(v<min)min=v; if(v>max)max=v; }
            double range = (max-min)==0?1:(max-min);
            String ticks = "▁▂▃▄▅▆▇█";
            StringBuilder sb = new StringBuilder();
            for (int i=vals.size()-n;i<vals.size();i++){
                double norm = (vals.get(i)-min)/range;
                int idx = (int)Math.floor(norm*(ticks.length()-1));
                sb.append(ticks.charAt(idx));
            }
            return sb.toString();
        }
        static String formatDuration(long nanos){
            long ms = TimeUnit.NANOSECONDS.toMillis(nanos);
            long h = ms/3600000; ms%=3600000;
            long m = ms/60000; ms%=60000;
            long s = ms/1000; ms%=1000;
            return String.format("%02dh:%02dm:%02ds.%03d", h,m,s,ms);
        }
    }

    // ===== MLP from scratch =====
    static final class MLP {
        final int D,H,C;
        double[][] W1; double[] b1;
        double[][] W2; double[] b2;
        double[][] W3; double[] b3;
        final Random rnd;

        MLP(int dim,int hidden,int classes,long seed){
            D=dim; H=hidden; C=classes; rnd=new Random(seed);
            W1 = randHe(D,H); b1 = new double[H];
            W2 = randHe(H,H); b2 = new double[H];
            W3 = randHe(H,C); b3 = new double[C];
        }
        double[][] randHe(int in,int out){
            double[][] W=new double[in][out];
            double s=Math.sqrt(2.0/in);
            for(int i=0;i<in;i++) for(int j=0;j<out;j++) W[i][j]=rnd.nextGaussian()*s;
            return W;
        }

        static final class ForwardCache {
            final double[] x,z1,a1,z2,a2,z3,p;
            ForwardCache(double[] x,double[] z1,double[] a1,double[] z2,double[] a2,double[] z3,double[] p){
                this.x=x; this.z1=z1; this.a1=a1; this.z2=z2; this.a2=a2; this.z3=z3; this.p=p;
            }
        }

        ForwardCache forward(double[] x){
            double[] z1=new double[H], a1=new double[H];
            gemvAdd(x,W1,b1,z1); reluInPlace(z1,a1);
            double[] z2=new double[H], a2=new double[H];
            gemvAdd(a1,W2,b2,z2); reluInPlace(z2,a2);
            double[] z3=new double[C]; gemvAdd(a2,W3,b3,z3);
            double[] p=softmax(z3);
            return new ForwardCache(x,z1,a1,z2,a2,z3,p);
        }
        double[] predictProba(double[] x){ return forward(x).p; }
        int predict(double[] x){ return argmax(predictProba(x)); }

        // training with dashboard hooks and validation
        void fit(List<Sample> train, List<Sample> val, int epochs, double lr, int batch, long seed, Dashboard dash){
            Random shuf=new Random(seed);
            int n=train.size(); int[] idx=new int[n]; for(int i=0;i<n;i++) idx[i]=i;

            // gradient buffers
            double[][] gW1=new double[D][H]; double[] gb1=new double[H];
            double[][] gW2=new double[H][H]; double[] gb2=new double[H];
            double[][] gW3=new double[H][C]; double[] gb3=new double[C];

            long epochStart=System.nanoTime();
            for(int e=1;e<=epochs;e++){
                shuffle(idx, shuf);
                int batchesTotal = (n + batch - 1)/batch;
                int bDone=0;
                double epochLoss=0.0; int epochCount=0;

                for(int start=0; start<n; start+=batch){
                    int end=Math.min(start+batch, n);
                    int bsz=end-start;

                    zero(gW1); Arrays.fill(gb1,0);
                    zero(gW2); Arrays.fill(gb2,0);
                    zero(gW3); Arrays.fill(gb3,0);

                    double batchLoss=0;

                    for(int ii=start; ii<end; ii++){
                        Sample s=train.get(idx[ii]);
                        ForwardCache c=forward(s.x);

                        // CE loss
                        double ptrue = Math.max(1e-12, c.p[s.y]);
                        batchLoss += -Math.log(ptrue);

                        double[] dz3=Arrays.copyOf(c.p, C); dz3[s.y]-=1.0;
                        outerAcc(c.a2,dz3,gW3); addInPlace(gb3,dz3);

                        double[] da2=gemvT(dz3,W3);
                        double[] dz2=new double[H];
                        for(int j=0;j<H;j++) dz2[j]=(c.z2[j]>0?1:0)*da2[j];
                        outerAcc(c.a1,dz2,gW2); addInPlace(gb2,dz2);

                        double[] da1=gemvT(dz2,W2);
                        double[] dz1=new double[H];
                        for(int j=0;j<H;j++) dz1[j]=(c.z1[j]>0?1:0)*da1[j];
                        outerAcc(c.x,dz1,gW1); addInPlace(gb1,dz1);
                    }

                    double inv=1.0/bsz;
                    sgdStep(W1,gW1,b1,gb1,lr*inv);
                    sgdStep(W2,gW2,b2,gb2,lr*inv);
                    sgdStep(W3,gW3,b3,gb3,lr*inv);

                    epochLoss += batchLoss;
                    epochCount += bsz;
                    bDone++;

                    if (dash.enabled && (bDone%Math.max(1,batchesTotal/10)==0 || bDone==batchesTotal)){
                        double trainLossAvg = epochLoss/epochCount;
                        double[] valStats = evalVal(val);
                        dash.addTrainLoss(trainLossAvg);
                        dash.addVal(valStats[0], valStats[1]);
                        dash.renderHeader("DigitClassifier • Training Dashboard");
                        dash.renderHyperparams(epochs, lr, batch, H, true, 0.0, val.size()/(double)(val.size()+train.size()));
                        dash.renderProgress(e, epochs, bDone, batchesTotal);
                        dash.renderStats(trainLossAvg, valStats[0], valStats[1]);
                        dash.renderTiming();
                        dash.renderSectionSeparator();
                        dash.renderLog();
                    }
                }
                long epochEnd=System.nanoTime();
                dash.log(String.format("epoch %d done in %.2fs", e, (epochEnd-epochStart)/1e9));
                epochStart=System.nanoTime();
            }
        }

        // validation: returns [acc, macroPrec]
        double[] evalVal(List<Sample> val){
            if (val.isEmpty()) return new double[]{Double.NaN, Double.NaN};
            int[] yt=new int[val.size()], yp=new int[val.size()];
            for (int i=0;i<val.size();i++){ yt[i]=val.get(i).y; yp[i]=predict(val.get(i).x); }
            int[][] cm = confusionMatrix(yt, yp);
            double acc = accuracy(yt, yp);
            double mp = macroPrecision(cm);
            return new double[]{acc, mp};
        }

        // math helpers
        static void gemvAdd(double[] x,double[][] W,double[] b,double[] out){
            Arrays.fill(out,0.0); int n=x.length,m=out.length;
            for(int j=0;j<m;j++){ double s=b[j]; for(int i=0;i<n;i++) s+=x[i]*W[i][j]; out[j]=s; }
        }
        static double[] gemvT(double[] v,double[][] W){
            int n=W.length,m=W[0].length; double[] out=new double[n];
            for(int i=0;i<n;i++){ double s=0; for(int j=0;j<m;j++) s+=W[i][j]*v[j]; out[i]=s; }
            return out;
        }
        static void reluInPlace(double[] z,double[] out){ for(int i=0;i<z.length;i++) out[i] = z[i]>0?z[i]:0.0; }
        static double[] softmax(double[] z){
            double max=Double.NEGATIVE_INFINITY; for(double v:z) if(v>max) max=v;
            double sum=0; double[] p=new double[z.length];
            for(int i=0;i<z.length;i++){ p[i]=Math.exp(z[i]-max); sum+=p[i]; }
            for(int i=0;i<z.length;i++) p[i]/=sum; return p;
        }
        static void outerAcc(double[] a,double[] b,double[][] out){
            for(int i=0;i<a.length;i++){ double ai=a[i]; for(int j=0;j<b.length;j++) out[i][j]+=ai*b[j]; }
        }
        static void addInPlace(double[] a,double[] b){ for(int i=0;i<a.length;i++) a[i]+=b[i]; }
        static void sgdStep(double[][] W,double[][] gW,double[] b,double[] gb,double lr){
            for(int i=0;i<W.length;i++) for(int j=0;j<W[0].length;j++) W[i][j]-=lr*gW[i][j];
            for(int j=0;j<b.length;j++) b[j]-=lr*gb[j];
        }
        static void zero(double[][] M){ for(int i=0;i<M.length;i++) Arrays.fill(M[i],0.0); }
        static void shuffle(int[] a, Random r){ for(int i=a.length-1;i>0;i--){ int j=r.nextInt(i+1); int t=a[i]; a[i]=a[j]; a[j]=t; } }
        static int argmax(double[] v){ int bi=0; double bv=v[0]; for(int i=1;i<v.length;i++) if(v[i]>bv){bv=v[i]; bi=i;} return bi; }
    }

    // ===== simple kNN (for ensemble at test time only) =====
    static final class KNN {
        final List<Sample> train;
        KNN(List<Sample> train){ this.train=train; }
        double[] proba(double[] x){
            class E{double d; int y; E(double d,int y){this.d=d; this.y=y;}}
            PriorityQueue<E> pq=new PriorityQueue<>((a,b)->Double.compare(b.d,a.d));
            for (Sample s: train){
                double d=l2(x,s.x);
                if (pq.size()<KNN_K) pq.add(new E(d,s.y));
                else if (d<pq.peek().d){ pq.poll(); pq.add(new E(d,s.y)); }
            }
            double[] p=new double[NUM_CLASSES];
            for (E e: pq) p[e.y]+=1.0;
            for (int i=0;i<p.length;i++) p[i]/=KNN_K;
            return p;
        }
        static double l2(double[] a,double[] b){ double s=0; for(int i=0;i<a.length;i++){ double d=a[i]-b[i]; s+=d*d; } return Math.sqrt(s); }
    }

    // ===== folds =====
    static final class FoldResult {
        final double acc, macroPrec; final int[][] cm;
        FoldResult(double acc,double mp,int[][]cm){ this.acc=acc; this.macroPrec=mp; this.cm=cm; }
    }

    static FoldResult runFold(List<Sample> trainAll, List<Sample> test,
                              int epochs, double lr, int batch, int hidden,
                              boolean useKNN, double alpha,
                              boolean dashOn, double valFrac){
        Dashboard dash=new Dashboard(dashOn);

        // split train into train/val for live metrics
        List<Sample> train = new ArrayList<>();
        List<Sample> val = new ArrayList<>();
        splitTrainVal(trainAll, valFrac, train, val, RNG_SEED+7);

        dash.renderHeader("DigitClassifier • Training Dashboard");
        dash.renderHyperparams(epochs, lr, batch, hidden, useKNN, alpha, valFrac);
        dash.log("start training fold");

        MLP mlp = new MLP(DIM, hidden, NUM_CLASSES, RNG_SEED);
        mlp.fit(train, val, epochs, lr, batch, RNG_SEED+1, dash);

        dash.log("training complete; evaluating test set...");

        // optional kNN head at test time
        KNN knn = useKNN ? new KNN(trainAll) : null;

        int n=test.size();
        int[] yt=new int[n], yp=new int[n];
        for (int i=0;i<n;i++){
            Sample s=test.get(i); yt[i]=s.y;
            double[] pM = mlp.predictProba(s.x);
            if (useKNN){
                double[] pK = knn.proba(s.x);
                for (int c=0;c<NUM_CLASSES;c++) pM[c] = (1-alpha)*pM[c] + alpha*pK[c];
            }
            yp[i] = argmax(pM);
        }
        int[][] cm = confusionMatrix(yt, yp);
        double acc = accuracy(yt, yp);
        double mp = macroPrecision(cm);

        dash.log(String.format("test acc=%.4f macroPrec=%.4f", acc, mp));
        if (dash.enabled){
            Dashboard.println("Final test confusion matrix:");
            Dashboard.println(cmToString(cm));
        }

        return new FoldResult(acc, mp, cm);
    }

    static void splitTrainVal(List<Sample> all, double valFrac, List<Sample> train, List<Sample> val, long seed){
        ArrayList<Sample> copy = new ArrayList<>(all);
        Collections.shuffle(copy, new Random(seed));
        int v = (int)Math.round(copy.size()*Math.max(0, Math.min(0.5, valFrac)));
        val.addAll(copy.subList(0, v));
        train.addAll(copy.subList(v, copy.size()));
    }

    static int argmax(double[] v){ int bi=0; double bv=v[0]; for(int i=1;i<v.length;i++) if(v[i]>bv){bv=v[i]; bi=i;} return bi; }

    // ===== main =====
    public static void main(String[] args) throws Exception {
        if (args.length<2){
            System.err.println("Usage: java DigitClassifier dataSet1.csv dataSet2.csv [epochs=25] [lr=0.05] [batch=32] [hidden=64] [useKNN=1] [alpha=0.25] [dash=1] [valFrac=0.1]");
            System.exit(1);
        }
        String p1=args[0], p2=args[1];
        int epochs   = (args.length>=3)? Integer.parseInt(args[2]) : DEFAULT_EPOCHS;
        double lr    = (args.length>=4)? Double.parseDouble(args[3]) : DEFAULT_LR;
        int batch    = (args.length>=5)? Integer.parseInt(args[4]) : DEFAULT_BATCH;
        int hidden   = (args.length>=6)? Integer.parseInt(args[5]) : DEFAULT_H;
        boolean useK = (args.length>=7)? Integer.parseInt(args[6])!=0 : true;
        double alpha = (args.length>=8)? Double.parseDouble(args[7]) : DEFAULT_ALPHA;
        boolean dash = (args.length>=9)? Integer.parseInt(args[8])!=0 : true;
        double valF  = (args.length>=10)? Double.parseDouble(args[9]) : 0.10;

        List<Sample> D1 = loadCSV(p1);
        List<Sample> D2 = loadCSV(p2);
        System.out.printf("Loaded D1=%d D2=%d | epochs=%d lr=%.4f batch=%d hidden=%d useKNN=%b alpha=%.2f dash=%b valFrac=%.2f%n",
                D1.size(), D2.size(), epochs, lr, batch, hidden, useK, alpha, dash, valF);

        long t0 = System.nanoTime();
        FoldResult A = runFold(D1, D2, epochs, lr, batch, hidden, useK, alpha, dash, valF);
        FoldResult B = runFold(D2, D1, epochs, lr, batch, hidden, useK, alpha, dash, valF);
        long t1 = System.nanoTime();

        double avgAcc = (A.acc + B.acc)/2.0;
        double avgMP  = (A.macroPrec + B.macroPrec)/2.0;

        System.out.println("\n=== Fold A (train D1 → test D2) ===");
        System.out.printf("Accuracy: %.4f%n", A.acc);
        System.out.printf("Macro Precision: %.4f%n", A.macroPrec);
        System.out.println("Confusion Matrix (rows=true, cols=pred):");
        System.out.print(cmToString(A.cm));

        System.out.println("\n=== Fold B (train D2 → test D1) ===");
        System.out.printf("Accuracy: %.4f%n", B.acc);
        System.out.printf("Macro Precision: %.4f%n", B.macroPrec);
        System.out.println("Confusion Matrix (rows=true, cols=pred):");
        System.out.print(cmToString(B.cm));

        System.out.println("\n=== Two-fold summary ===");
        System.out.printf("Average Accuracy: %.4f%n", avgAcc);
        System.out.printf("Average Macro Precision: %.4f%n", avgMP);
        System.out.printf("Total wall time: %.2fs%n", (t1-t0)/1e9);
    }
}

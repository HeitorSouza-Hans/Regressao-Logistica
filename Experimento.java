import java.util.Random;

public class Experimento {
    static final int N = 20;  
    static final int K = 100;   
    static final double TAXA = 0.5; 
    static final int TESTE = 10000; 

    static double[] pesos;
    static double vies;

    public static void main(String[] args) {
        Random r = new Random(42);
        double[] regra = new double[N]; 
        for (int j = 0; j < N; j++) regra[j] = r.nextGaussian();
        double[][] aq = gerarDados(1000, r);
        treinar(aq, gerarRespostas(aq, regra, r));

        System.out.println("itens | treino (ms) | classificar (ms) | dados (MB) | acerto");

        for (int d : new int[]{1000, 10000, 100000}) {
            long antes = memoriaUsada();
            double[][] x = gerarDados(d, r);
            int[] y = gerarRespostas(x, regra, r);
            double mb = (memoriaUsada() - antes) / (1024.0 * 1024.0);

            long inicio = System.nanoTime();
            treinar(x, y);
            double tTreino = (System.nanoTime() - inicio) / 1e6;

            inicio = System.nanoTime();
            int positivos = 0;
            for (int i = 0; i < d; i++) positivos += classificar(x[i]);
            double tClassificar = (System.nanoTime() - inicio) / 1e6;

            double[][] xt = gerarDados(TESTE, r);
            int[] yt = gerarRespostas(xt, regra, r);
            int certos = 0;
            for (int i = 0; i < TESTE; i++) {
                if (classificar(xt[i]) == yt[i]) certos++;
            }

            System.out.printf("%d | %.1f | %.2f | %.2f | %.1f%%%n",
                    d, tTreino, tClassificar, mb, 100.0 * certos / TESTE);
            if (positivos < 0) System.out.println();
        }
        System.out.println("Memoria do modelo pronto: " + (N + 1) * 8 + " bytes");
    }

    static double sigmoide(double z) {
        return 1.0 / (1.0 + Math.exp(-z));
    }

    static double probabilidade(double[] item) {
        double soma = vies;
        for (int j = 0; j < N; j++) soma += pesos[j] * item[j];
        return sigmoide(soma);
    }

    static int classificar(double[] item) {
        return probabilidade(item) >= 0.5 ? 1 : 0;
    }

    static void treinar(double[][] x, int[] y) {
        pesos = new double[N];
        vies = 0;
        int d = x.length;
        for (int volta = 0; volta < K; volta++) {
            double[] ajuste = new double[N];
            double ajusteVies = 0;
            for (int i = 0; i < d; i++) {
                double erro = probabilidade(x[i]) - y[i];
                for (int j = 0; j < N; j++) ajuste[j] += erro * x[i][j];
                ajusteVies += erro;
            }
            for (int j = 0; j < N; j++) pesos[j] -= TAXA * ajuste[j] / d;
            vies -= TAXA * ajusteVies / d;
        }
    }

    static double[][] gerarDados(int d, Random r) {
        double[][] x = new double[d][N];
        for (int i = 0; i < d; i++)
            for (int j = 0; j < N; j++) x[i][j] = r.nextGaussian();
        return x;
    }

    static int[] gerarRespostas(double[][] x, double[] regra, Random r) {
        int[] y = new int[x.length];
        for (int i = 0; i < x.length; i++) {
            double soma = r.nextGaussian(); // um pouco de ruído
            for (int j = 0; j < N; j++) soma += regra[j] * x[i][j];
            y[i] = soma >= 0 ? 1 : 0;
        }
        return y;
    }

    static long memoriaUsada() {
        Runtime rt = Runtime.getRuntime();
        System.gc();
        return rt.totalMemory() - rt.freeMemory();
    }
}
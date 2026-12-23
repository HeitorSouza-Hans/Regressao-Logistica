import java.util.Random;

public class RegressaoLogistica {
    static final int N = 20;  // número de características de cada item
    static final int K = 100; // número de voltas do treinamento
    static final double TAXA = 0.5; // tamanho de cada ajuste nos pesos
    static final int TESTE = 10000; // itens novos usados só para medir o acerto

    // guarda o que o modelo aprende
    static double[] pesos;
    static double vies;    

    public static void main(String[] args) {
        // treino descartável para limpar o tempo de execução e tirar somente o usado no treinamento ou classificação
        Random r = new Random(42);                          
        double[] regra = new double[N];                    
        for (int j = 0; j < N; j++) regra[j] = r.nextGaussian();  
        double[][] aq = gerarDados(1000, r);       
        treinar(aq, gerarRespostas(aq, regra, r));        

        // programa real cmc aq
        System.out.println("itens | treino (ms) | classificar (ms) | dados (MB) | acerto");

        for (int d : new int[]{1000, 10000, 100000, 1000000}) {   // cada tamanho de tst - OBS: TAMANHO 1mi consome 1.7gb RAM, se alterar para mais, é sua conta em risco
            long antes = memoriaUsada();                    // memória antes de criar os dados
            double[][] x = gerarDados(d, r);                // tabela de d itens x N características
            int[] y = gerarRespostas(x, regra, r);          // resposta certa (0 ou 1) de cada item
            double mb = (memoriaUsada() - antes) / (1024.0 * 1024.0);   // memória dos dados em MB

            long inicio = System.nanoTime();                // começa o cronômetro
            treinar(x, y);                                  // treina o modelo
            double tTreino = (System.nanoTime() - inicio) / 1e6;        // tempo de treino em ms

            inicio = System.nanoTime();                     // reinicia o cronômetro
            int positivos = 0;                              // conta respostas 1 (evita o Java pular o laço)
            for (int i = 0; i < d; i++) positivos += classificar(x[i]); // classifica todos os itens
            double tClassificar = (System.nanoTime() - inicio) / 1e6;   // tempo de classificar em ms

            double[][] xt = gerarDados(TESTE, r);           // itens novos que o modelo nunca viu
            int[] yt = gerarRespostas(xt, regra, r);        // respostas certas desses itens
            int certos = 0;                                 // contador de acertos
            for (int i = 0; i < TESTE; i++) {
                if (classificar(xt[i]) == yt[i]) certos++;  // acertou: soma 1
            }

            System.out.printf("%d | %.1f | %.2f | %.2f | %.1f%%%n",
                    d, tTreino, tClassificar, mb, 100.0 * certos / TESTE);   // linha da tabela
            if (positivos < 0) System.out.println();        // nunca acontece; só usa a variável positivos
        }
        System.out.println("Memoria do modelo pronto: " + (N + 1) * 8 + " bytes");   // N pesos + viés, 8 bytes cada
    }

    static double sigmoide(double z) {
        return 1.0 / (1.0 + Math.exp(-z));                  // transforma qualquer número em valor entre 0 e 1
    }

    static double probabilidade(double[] item) {
        double soma = vies;                                 // começa com o viés
        for (int j = 0; j < N; j++) soma += pesos[j] * item[j];   // soma peso x característica
        return sigmoide(soma);                              // converte a soma em probabilidade
    }

    static int classificar(double[] item) {
        return probabilidade(item) >= 0.5 ? 1 : 0;         // 0,5 ou mais: classe 1; senão: classe 0
    }

    static void treinar(double[][] x, int[] y) {
        pesos = new double[N];                              // começa sem saber nada: pesos zerados
        vies = 0;
        int d = x.length;                                   // quantidade de itens
        for (int volta = 0; volta < K; volta++) {           // k voltas
            double[] ajuste = new double[N];                // soma de quanto cada peso deve mudar
            double ajusteVies = 0;                          // o mesmo para o viés
            for (int i = 0; i < d; i++) {                   // d itens
                double erro = probabilidade(x[i]) - y[i];   // erro = o que o modelo disse - o certo
                for (int j = 0; j < N; j++) ajuste[j] += erro * x[i][j];   // n características
                ajusteVies += erro;
            }
            for (int j = 0; j < N; j++) pesos[j] -= TAXA * ajuste[j] / d;  // ajusta pesos (média dos erros)
            vies -= TAXA * ajusteVies / d;                  // ajusta o viés, uma vez por volta
        }
    }

    static double[][] gerarDados(int d, Random r) {
        double[][] x = new double[d][N];                    // d linhas (itens) x N colunas (características)
        for (int i = 0; i < d; i++)
            for (int j = 0; j < N; j++) x[i][j] = r.nextGaussian();   // número aleatório em torno de 0
        return x;
    }

    static int[] gerarRespostas(double[][] x, double[] regra, Random r) {
        int[] y = new int[x.length];                        // uma resposta (0 ou 1) por item
        for (int i = 0; i < x.length; i++) {
            double soma = r.nextGaussian();                 // um pouco de ruído
            for (int j = 0; j < N; j++) soma += regra[j] * x[i][j];   // aplica a regra secreta
            y[i] = soma >= 0 ? 1 : 0;                       // resultado positivo: 1; senão: 0
        }
        return y;
    }

    static long memoriaUsada() {
        Runtime rt = Runtime.getRuntime();
        System.gc();                                        // limpa o que não é usado, para medir melhor
        return rt.totalMemory() - rt.freeMemory();          // memória em uso agora, em bytes
    }
}
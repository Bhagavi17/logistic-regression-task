# src/05_plot_sigmoid.py
import numpy as np, matplotlib.pyplot as plt, os
def sigmoid(z): return 1.0/(1.0+np.exp(-z))
def main():
    outpath='outputs/sigmoid_plot.png'; os.makedirs(os.path.dirname(outpath) or '.', exist_ok=True)
    z = np.linspace(-10,10,500); s = sigmoid(z)
    plt.figure(); plt.plot(z,s); plt.axvline(0, linestyle='--'); plt.xlabel('Logit z'); plt.ylabel('Sigmoid σ(z)'); plt.title('Sigmoid function'); plt.grid(True); plt.tight_layout(); plt.savefig(outpath); plt.close()
    print('Saved', outpath)
if __name__=='__main__': main()

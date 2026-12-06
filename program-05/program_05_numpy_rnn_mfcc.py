"""
PROGRAM 5: NumPy RNN, BPTT, numerical gradient check and spoken digits
The RNN is implemented from scratch using NumPy.
For spoken-digit classification, provide prepared MFCC data in:
    program-05/spoken_digits_mfcc.npz
with arrays X (N,T,F) and y (N,) containing integer labels 0..9.
Optional lengths array can contain valid sequence lengths.
"""
import os, numpy as np
os.makedirs("program-05",exist_ok=True)
np.random.seed(7)

def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-40,40)))
def softmax(x):
    z=x-np.max(x,axis=-1,keepdims=True); e=np.exp(z); return e/e.sum(axis=-1,keepdims=True)

class TinyRNN:
    def __init__(self,input_size,hidden_size,classes):
        self.Wx=np.random.randn(input_size,hidden_size)*.1
        self.Wh=np.random.randn(hidden_size,hidden_size)*.1
        self.bh=np.zeros(hidden_size)
        self.Wy=np.random.randn(hidden_size,classes)*.1
        self.by=np.zeros(classes)
    def forward(self,x):
        hs=[np.zeros(self.Wh.shape[0])]
        for xt in x:
            hs.append(np.tanh(xt@self.Wx+hs[-1]@self.Wh+self.bh))
        probs=softmax(hs[-1]@self.Wy+self.by)
        return probs,np.array(hs)
    def loss_and_grads(self,x,label):
        probs,hs=self.forward(x); loss=-np.log(probs[label]+1e-12)
        dy=probs.copy(); dy[label]-=1
        grads={k:np.zeros_like(v) for k,v in self.params().items()}
        grads["Wy"]=np.outer(hs[-1],dy); grads["by"]=dy
        dh= self.Wy@dy
        for t in reversed(range(len(x))):
            da=dh*(1-hs[t+1]**2)
            grads["Wx"]+=np.outer(x[t],da)
            grads["Wh"]+=np.outer(hs[t],da)
            grads["bh"]+=da
            dh=self.Wh@da
        return loss,grads,hs
    def params(self): return {"Wx":self.Wx,"Wh":self.Wh,"bh":self.bh,"Wy":self.Wy,"by":self.by}
    def update(self,g,lr=.01):
        for k,v in self.params().items(): v-=lr*g[k]

def numerical_gradient_check():
    r=TinyRNN(3,4,2); x=np.random.randn(4,3); label=1
    _,g,_=r.loss_and_grads(x,label); eps=1e-5
    for name,param in r.params().items():
        idx=tuple(0 for _ in param.shape)
        old=param[idx]
        param[idx]=old+eps; lp=r.loss_and_grads(x,label)[0]
        param[idx]=old-eps; lm=r.loss_and_grads(x,label)[0]
        param[idx]=old
        numeric=(lp-lm)/(2*eps); analytic=g[name][idx]
        rel=abs(numeric-analytic)/(abs(numeric)+abs(analytic)+1e-8)
        print(f"{name}: analytic={analytic:.6f}, numeric={numeric:.6f}, relative_error={rel:.2e}")

def load_mfcc():
    path="program-05/spoken_digits_mfcc.npz"
    if not os.path.exists(path):
        print("\nMFCC file not found:",path)
        print("Add a prepared NPZ containing X (samples,time,MFCC-features) and y (digit labels 0-9).")
        print("The NumPy RNN and gradient check will still run; classification awaits the MFCC file.")
        return None
    data=np.load(path)
    return data["X"].astype(float),data["y"].astype(int)

def train_classifier(data,epochs=15):
    X,y=data
    X=(X-X.mean())/(X.std()+1e-8)
    order=np.random.permutation(len(X)); split=int(.8*len(X))
    tr,te=order[:split],order[split:]
    rnn=TinyRNN(X.shape[-1],64,10)
    for ep in range(epochs):
        np.random.shuffle(tr); total=0
        for i in tr:
            loss,g,_=rnn.loss_and_grads(X[i],y[i])
            # Global-norm clipping helps stabilize BPTT.
            norm=np.sqrt(sum(np.sum(v*v) for v in g.values()))
            if norm>5:
                g={k:v*(5/norm) for k,v in g.items()}
            rnn.update(g,.01); total+=loss
        print(f"Epoch {ep+1}: mean training loss={total/len(tr):.4f}")
    correct=0
    for i in te:
        pred,_=rnn.forward(X[i]); correct+=int(np.argmax(pred)==y[i])
    print("Spoken-digit test accuracy:",correct/max(1,len(te)))
    _,_,states=rnn.forward(X[te[0]])
    import matplotlib.pyplot as plt
    plt.figure(figsize=(9,4)); plt.imshow(states[1:].T,aspect="auto",origin="lower",cmap="viridis")
    plt.xlabel("Time step"); plt.ylabel("Hidden unit"); plt.title("RNN hidden-state evolution")
    plt.tight_layout(); plt.savefig("program-05/hidden_state_evolution.png")
    print("Saved hidden-state plot.")

if __name__=="__main__":
    print("Numerical gradient verification:")
    numerical_gradient_check()
    mfcc=load_mfcc()
    if mfcc is not None: train_classifier(mfcc)

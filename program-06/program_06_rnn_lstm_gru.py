"""
PROGRAM 6: SimpleRNN, LSTM and GRU memory task; gradient stability;
masked sentiment models and model comparison.
"""
import time, numpy as np, tensorflow as tf
from tensorflow.keras import layers,models
from datasets import load_dataset

SEED=42
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

def memory_data(n=6000,steps=30):
    # First bit is repeated as the final target after a long distractor sequence.
    x=np.random.randint(0,2,(n,steps,1)).astype("float32")
    y=x[:,0,0].astype("int32")
    # Reserve the final time step as a query marker. The model must retain
    # the first bit while processing distractor bits in the middle.
    x[:,-1,0]=2.0
    return x,y

def recurrent(kind,units=32):
    return {"SimpleRNN":layers.SimpleRNN,"LSTM":layers.LSTM,"GRU":layers.GRU}[kind](units)

def memory_experiment():
    x,y=memory_data()
    order=np.random.permutation(len(x)); tr,te=order[:5000],order[5000:]
    results=[]
    for kind in ["SimpleRNN","LSTM","GRU"]:
        model=models.Sequential([layers.Input((x.shape[1],1)),recurrent(kind),layers.Dense(2,activation="softmax")])
        model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
        start=time.time()
        h=model.fit(x[tr],y[tr],validation_split=.2,epochs=8,batch_size=64,verbose=0)
        elapsed=time.time()-start
        loss,acc=model.evaluate(x[te],y[te],verbose=0)
        row={"model":kind,"parameters":model.count_params(),"seconds":elapsed,"test_accuracy":float(acc)}
        results.append(row); print(row)
    import pandas as pd
    pd.DataFrame(results).to_csv("program-06/memory_task_comparison.csv",index=False)

def gradient_stability_demo():
    # Repeated multiplication illustrates shrinking/growing gradients through time.
    steps=40
    for recurrent_weight in [.5,1.0,1.5]:
        grad=1.0
        values=[]
        for _ in range(steps):
            grad*=recurrent_weight; values.append(abs(grad))
        print(f"Recurrent derivative {recurrent_weight}: final gradient magnitude={abs(grad):.3e}")
    print("Values below 1 tend to vanish; values above 1 can explode.")
    print("Gradient clipping caps the gradient norm before the optimizer update.")

def sentiment_experiment():
    ds=load_dataset("stanfordnlp/imdb")
    train=ds["train"].shuffle(seed=SEED).select(range(8000))
    test=ds["test"].shuffle(seed=SEED).select(range(2000))
    train_text=np.array(train["text"],dtype=object); y=np.array(train["label"])
    test_text=np.array(test["text"],dtype=object); yt=np.array(test["label"])
    vector=layers.TextVectorization(max_tokens=20000,output_mode="int",output_sequence_length=200)
    vector.adapt(tf.data.Dataset.from_tensor_slices(train_text).batch(256))
    a,b=vector(train_text),vector(test_text)
    results=[]
    for name,make in [
        ("SimpleRNN",lambda:layers.SimpleRNN(48)),
        ("Stacked BiLSTM",lambda:layers.Bidirectional(layers.LSTM(48,return_sequences=True))),
    ]:
        inp=layers.Input((200,),dtype="int64")
        z=layers.Embedding(20000,64,mask_zero=True)(inp)
        z=make()(z)
        if len(z.shape)==3: z=layers.GlobalMaxPooling1D()(z)
        out=layers.Dense(1,activation="sigmoid")(z)
        model=models.Model(inp,out)
        model.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy"])
        start=time.time()
        model.fit(a,y,validation_split=.2,epochs=3,batch_size=64,verbose=1)
        elapsed=time.time()-start
        loss,acc=model.evaluate(b,yt,verbose=0)
        row={"model":name,"parameters":model.count_params(),"seconds":elapsed,"test_accuracy":float(acc)}
        results.append(row); print(row)
    import pandas as pd
    pd.DataFrame(results).to_csv("program-06/sentiment_comparison.csv",index=False)

if __name__=="__main__":
    import os
    os.makedirs("program-06",exist_ok=True)
    print("1) Synthetic long-range memory task")
    memory_experiment()
    print("\n2) Vanishing and exploding gradient demonstration")
    gradient_stability_demo()
    print("\n3) Sentiment classification with padding masks")
    sentiment_experiment()

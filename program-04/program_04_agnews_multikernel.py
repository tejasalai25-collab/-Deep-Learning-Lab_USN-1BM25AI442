"""
PROGRAM 4: Multi-kernel 1D CNN for AG News
Baseline: mean-pooled word embeddings
Extension: character n-gram branch fused with word features
Ablation: compare baseline, multi-kernel CNN, and word+character model.
Install: pip install -r requirements.txt
Run: python program-04/program_04_agnews_multikernel.py
"""
import re, string, numpy as np, tensorflow as tf
from tensorflow.keras import layers, models
from datasets import load_dataset

SEED=42
TRAIN_N, TEST_N, EPOCHS=12000, 3000, 5
MAX_WORDS, MAX_LEN, CHAR_LEN=20000, 80, 300
tf.keras.utils.set_random_seed(SEED)

def clean(text):
    return re.sub(r"\s+"," ",text.lower()).strip()

def load_ag_news():
    ds=load_dataset("fancyzhx/ag_news")
    tr=ds["train"].shuffle(seed=SEED).select(range(TRAIN_N))
    te=ds["test"].shuffle(seed=SEED).select(range(TEST_N))
    return ([clean(x) for x in tr["text"]],np.array(tr["label"]),
            [clean(x) for x in te["text"]],np.array(te["label"]))

def vectorize(train_text,test_text):
    word=layers.TextVectorization(max_tokens=MAX_WORDS,output_mode="int",output_sequence_length=MAX_LEN)
    word.adapt(tf.data.Dataset.from_tensor_slices(train_text).batch(256))
    char=layers.TextVectorization(max_tokens=100,standardize=None,split="character",
                                  output_mode="int",output_sequence_length=CHAR_LEN)
    char.adapt(tf.data.Dataset.from_tensor_slices(train_text).batch(256))
    return word(tf.constant(train_text)),word(tf.constant(test_text)),char(tf.constant(train_text)),char(tf.constant(test_text)),word,char

def build_mean(vocab):
    inp=layers.Input((MAX_LEN,))
    x=layers.Embedding(vocab,64,mask_zero=True)(inp)
    x=layers.GlobalAveragePooling1D()(x)
    x=layers.Dense(64,activation="relu")(x)
    return models.Model(inp,layers.Dense(4,activation="softmax")(x),name="mean_embedding")

def build_multikernel(vocab, use_char=False, char_vocab=100):
    wi=layers.Input((MAX_LEN,),name="word_ids")
    emb=layers.Embedding(vocab,96,mask_zero=True)(wi)
    branches=[layers.Conv1D(64,k,padding="same",activation="relu")(emb) for k in (3,4,5)]
    x=layers.Concatenate()(branches)
    x=layers.GlobalMaxPooling1D()(x)
    if use_char:
        ci=layers.Input((CHAR_LEN,),name="char_ids")
        c=layers.Embedding(char_vocab,24,mask_zero=True)(ci)
        c=layers.Conv1D(48,5,padding="same",activation="relu")(c)
        c=layers.GlobalMaxPooling1D()(c)
        x=layers.Concatenate()([x,c])
        inputs=[wi,ci]
    else:
        inputs=wi
    x=layers.Dropout(.3)(x)
    x=layers.Dense(96,activation="relu")(x)
    out=layers.Dense(4,activation="softmax")(x)
    return models.Model(inputs,out,name="multi_kernel_char" if use_char else "multi_kernel")

def run(name,model,inputs,labels,test_inputs,test_labels):
    model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    model.fit(inputs,labels,validation_split=.2,epochs=EPOCHS,batch_size=64,verbose=1)
    loss,acc=model.evaluate(test_inputs,test_labels,verbose=0)
    print(f"{name}: test accuracy={acc:.4f}")
    return {"model":name,"test_accuracy":float(acc),"test_loss":float(loss)}

if __name__=="__main__":
    train, y, test, yt=load_ag_news()
    wtr,wte,ctr,cte,wv,cv=vectorize(train,test)
    vocab=len(wv.get_vocabulary()); char_vocab=len(cv.get_vocabulary())
    results=[]
    results.append(run("Mean-pooled embedding",build_mean(vocab),wtr,y,wte,yt))
    results.append(run("Multi-kernel word CNN",build_multikernel(vocab),wtr,y,wte,yt))
    results.append(run("Multi-kernel word + character fusion",build_multikernel(vocab,True,char_vocab),
                       {"word_ids":wtr,"char_ids":ctr},y,
                       {"word_ids":wte,"char_ids":cte},yt))
    import pandas as pd
    pd.DataFrame(results).to_csv("program-04/ablation_results.csv",index=False)
    print("Ablation results saved to program-04/ablation_results.csv")

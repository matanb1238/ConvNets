import numpy as np
from numpy.random import randn


def Hot_Encoding(y):

    unique_values = np.unique(y)
    encode = np.zeros((len(y), len(unique_values)))
        
    for i, label in enumerate(y):
        encode[i, np.where(unique_values == label)[0][0]] = 1

    return encode

def softmax(z):
    e_z = np.exp(z-np.max(z, axis=1, keepdims=True))
    return e_z/np.sum(e_z, axis=1, keepdims=True)

# Cross Entropy loss function
class Network:
    def __init__(self, x, y):
        self.x = x
        self.y = Hot_Encoding(y)
        self.classes = np.unique(y)
    
    def fit(self, H=100, epochs=1000, lr =0.0001):
        N = self.x.shape[0]
        D_in = self.x.shape[1]
        D_out = self.classes.shape[0]

        w1 = randn(D_in, H)
        w2 = randn(H, D_out)

        for i in range(epochs):
            s0 = self.x.dot(w1)
            s1 = 1/(1+np.exp(-s0))
            s2 = s1.dot(w2)

            probs = softmax(s2)
            log_probs = -np.log(probs + 1e-8)
            cross_entropy_loss = -np.sum(self.y*log_probs, axis=1)

            loss = np.mean(cross_entropy_loss)
            print(loss)

            gard_s2 = (probs-self.y)/N
            gard_w2 = s1.T.dot(gard_s2)
            gard_s1 = gard_s2.dot(w2.T)
            gard_s0 = gard_s1*(1-s1)*(s1)
            gard_w1 = self.x.T.dot(gard_s0)

            w1-=lr*gard_w1
            w2-=lr*gard_w2

            




    
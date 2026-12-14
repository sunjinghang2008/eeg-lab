"""Source-regularized alignment and closed-form labeled calibration.

All fitting functions accept calibration/source data only. Test covariance
statistics and test labels are never fitted. Log-covariance coordinates are
the log-Euclidean analogue of tangent-space features.
"""
import numpy as np
from scipy.special import softmax


def trial_covariances(X):
    X=np.asarray(X,dtype=np.float64)
    X=X-X.mean(axis=-1,keepdims=True)
    C=X@X.transpose(0,2,1)/X.shape[-1]
    scale=np.trace(C,axis1=1,axis2=2)/C.shape[-1]
    return .99*C+.01*scale[:,None,None]*np.eye(C.shape[-1])


def inverse_sqrt(C):
    d,v=np.linalg.eigh(C)
    return (v*(np.maximum(d,max(float(np.max(d))*1e-9,1e-12))**-.5))@v.T


def alignment(calibration_covariances,source_reference,shrinkage=.2):
    if not len(calibration_covariances):return inverse_sqrt(source_reference)
    C=(1-shrinkage)*np.mean(calibration_covariances,axis=0)+shrinkage*source_reference
    return inverse_sqrt(C)


def align_covariances(C,W):return W@C@W.T


def align_trials(X,W):return np.einsum('cd,ndt->nct',W,X).astype(np.float32)


def log_features(C):
    d,v=np.linalg.eigh(C)
    d=np.maximum(d,1e-10)
    logged=(v*np.log(d)[:,None,:])@v.transpose(0,2,1)
    i,j=np.triu_indices(C.shape[-1])
    return logged[:,i,j]*np.where(i==j,1.,np.sqrt(2.))


def fit_ridge(features,labels,alpha=10.):
    mean=features.mean(0);std=features.std(0)+1e-6
    X=np.column_stack([(features-mean)/std,np.ones(len(features))])
    classes=np.arange(int(np.max(labels))+1)
    Y=np.where(np.asarray(labels)[:,None]==classes[None,:],1.,-1.)
    penalty=np.eye(X.shape[1])*alpha;penalty[-1,-1]=1e-8
    weights=np.linalg.solve(X.T@X+penalty,X.T@Y)
    return {'mean':mean,'std':std,'weights':weights,'classes':classes}


def design(head,features):
    return np.column_stack([(features-head['mean'])/head['std'],np.ones(len(features))])


def adapted_weights(head,cal_features,cal_labels,strength):
    W=head['weights']
    if not len(cal_features) or not np.isfinite(strength):return W.copy()
    X=design(head,cal_features)
    Y=np.where(np.asarray(cal_labels)[:,None]==head['classes'][None,:],1.,-1.)
    # Dual form stays small even when the backbone feature dimension is large.
    return W+X.T@np.linalg.solve(X@X.T+strength*np.eye(len(X)),Y-X@W)


def probabilities(head,features,weights=None,temperature=.5):
    return softmax(design(head,features)@(head['weights'] if weights is None else weights)/temperature,axis=1)


def choose_strength(head,cal_features,cal_labels,val_features,val_labels):
    best=(-1.,None)
    # Conservative tie-break: retain source prior whenever equally accurate.
    for strength in [np.inf,1000.,100.,10.,1.,.1]:
        W=adapted_weights(head,cal_features,cal_labels,strength)
        acc=float(np.mean((design(head,val_features)@W).argmax(1)==val_labels))
        if acc>best[0]:best=(acc,strength)
    return best[1],best[0]

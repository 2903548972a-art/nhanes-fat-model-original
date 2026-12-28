import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression

BASE=['age_years','female','bmi','waist_cm']
BRANCHES=['F0','F1a','F1b','F1c','F1d','F2_distribution','F3_log','F3_rcs','F_sex_interaction','F_bmi_interaction']
class FatFeatures(BaseEstimator,TransformerMixin):
    def __init__(self,branch='F0'): self.branch=branch
    def fit(self,X,y=None):
        extra={'F0':[], 'F1a':['body_fat_percent'],'F1b':['vat_mass_g'],'F1c':['body_fat_percent','vat_mass_g'],'F1d':['trunk_fat_kg'],'F2_distribution':['vat_mass_g','trunk_fat_kg','total_fat_kg'],'F3_log':['vat_mass_g'],'F3_rcs':['vat_mass_g'],'F_sex_interaction':['vat_mass_g'],'F_bmi_interaction':['vat_mass_g']}
        self.cols_=BASE+extra[self.branch]
        self.imputer_=SimpleImputer(strategy='median',keep_empty_features=True).fit(X[self.cols_])
        a=self.imputer_.transform(X[self.cols_])
        if self.branch=='F2_distribution':self.resid_=LinearRegression().fit(a[:,[2]],a[:,4])
        if self.branch=='F3_rcs':
            self.knots_=np.quantile(a[:,4],[.05,.35,.65,.95])
            if np.min(np.diff(self.knots_))<=0:raise ValueError('Repeated spline knots')
        if self.branch=='F_bmi_interaction':self.bmi_mean_=a[:,2].mean()
        return self
    def transform(self,X):
        a=self.imputer_.transform(X[self.cols_]);b=self.branch
        if b=='F2_distribution':return np.c_[a[:,:4],a[:,4]-self.resid_.predict(a[:,[2]]),a[:,5]/np.maximum(a[:,6],1e-8)]
        if b=='F3_log':a[:,4]=np.log1p(a[:,4])
        if b=='F3_rcs':
            x=a[:,4];k=self.knots_;u=[]
            for t in k[:-2]:
                u.append((np.maximum(x-t,0)**3-np.maximum(x-k[-2],0)**3*(k[-1]-t)/(k[-1]-k[-2])+np.maximum(x-k[-1],0)**3*(k[-2]-t)/(k[-1]-k[-2]))/(k[-1]-k[0])**2)
            return np.c_[a,*u]
        if b=='F_sex_interaction':return np.c_[a,a[:,4]*a[:,1]]
        if b=='F_bmi_interaction':return np.c_[a,a[:,4]*(a[:,2]-self.bmi_mean_)]
        return a
    def get_feature_names_out(self,input_features=None):
        if self.branch=='F2_distribution':return np.array(BASE+['vat_bmi_residual','trunk_fat_fraction'])
        if self.branch=='F3_log':return np.array(BASE+['log1p_vat'])
        if self.branch=='F3_rcs':return np.array(self.cols_+['vat_rcs1','vat_rcs2'])
        if self.branch.endswith('interaction'):return np.array(self.cols_+[self.branch])
        return np.array(self.cols_)

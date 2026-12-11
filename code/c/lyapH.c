/* General family G:
 x1' = -a x1 + b x2 x3 - k x2 x4 + q1 x4
 x2' =  c x2 - h x1 x3 - k2 x2 x4 + r x4
 x3' =  m x2^2 - n x3
 x4' = -d x4 + k2 x2^2 + (h/b) k x1 x2 + al x1 + be x2
 usage: lyapG k k2 r d q1 al be [h Ttr T x0..x3] */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#define N 4
double a=16,b=0.5,c=10,H=6,m=18,n=5,k,k2,r,d,q1,al,be,q3,c0;
static void f(const double*s,double*o){double x1=s[0],x2=s[1],x3=s[2],x4=s[3];
 o[0]=-a*x1+b*x2*x3-k*x2*x4+q1*x4; o[1]=c*x2-H*x1*x3-k2*x2*x4+r*x4; o[2]=m*x2*x2-n*x3+q3*x4; o[3]=-d*x4+k2*x2*x2+(H/b)*k*x1*x2+al*x1+be*x2+c0;}
static void jac(const double*s,double J[N][N]){double x1=s[0],x2=s[1],x3=s[2],x4=s[3];double g=H/b;
 J[0][0]=-a;J[0][1]=b*x3-k*x4;J[0][2]=b*x2;J[0][3]=-k*x2+q1;
 J[1][0]=-H*x3;J[1][1]=c-k2*x4;J[1][2]=-H*x1;J[1][3]=-k2*x2+r;
 J[2][0]=0;J[2][1]=2*m*x2;J[2][2]=-n;J[2][3]=q3;
 J[3][0]=g*k*x2+al;J[3][1]=2*k2*x2+g*k*x1+be;J[3][2]=0;J[3][3]=-d;}
static void F(const double*s,double*ds){f(s,ds);double J[N][N];jac(s,J);
 for(int kk=0;kk<N;kk++)for(int i=0;i<N;i++){double v=0;for(int j=0;j<N;j++)v+=J[i][j]*s[N+kk*N+j];ds[N+kk*N+i]=v;}}
int main(int argc,char**argv){
 k=atof(argv[1]);k2=atof(argv[2]);r=atof(argv[3]);d=atof(argv[4]);q1=atof(argv[5]);al=atof(argv[6]);be=atof(argv[7]);q3=atof(argv[8]);c0=atof(argv[9]);
 double h=argc>10?atof(argv[10]):0.002,Ttr=argc>11?atof(argv[11]):50,T=argc>12?atof(argv[12]):150;
 double x0[4]={0.1,0.2,0.3,0.1}; if(argc>16)for(int i=0;i<4;i++)x0[i]=atof(argv[13+i]);
 const int M=N+N*N;double s[M],K1[M],K2[M],K3[M],K4[M],t[M];memset(s,0,sizeof s);
 for(int i=0;i<N;i++)s[i]=x0[i];for(int kk=0;kk<N;kk++)s[N+kk*N+kk]=1;
 double sum[N]={0},mx[N],mn[N];for(int i=0;i<N;i++){mx[i]=-1e300;mn[i]=1e300;}
 long ns=(long)((Ttr+T)/h),nt=(long)(Ttr/h);
 for(long it=0;it<ns;it++){
  F(s,K1);for(int i=0;i<M;i++)t[i]=s[i]+0.5*h*K1[i];F(t,K2);for(int i=0;i<M;i++)t[i]=s[i]+0.5*h*K2[i];
  F(t,K3);for(int i=0;i<M;i++)t[i]=s[i]+h*K3[i];F(t,K4);for(int i=0;i<M;i++)s[i]+=h/6*(K1[i]+2*K2[i]+2*K3[i]+K4[i]);
  int bad=0;for(int i=0;i<N;i++)if(!isfinite(s[i])||fabs(s[i])>1e6)bad=1;
  if(bad){printf("DIV %g %g %g %g %g %g %g\n",k,k2,r,d,q1,al,be);return 0;}
  for(int kk=0;kk<N;kk++){double*v=&s[N+kk*N];for(int q=0;q<kk;q++){double*u=&s[N+q*N];double dd=0;for(int i=0;i<N;i++)dd+=v[i]*u[i];for(int i=0;i<N;i++)v[i]-=dd*u[i];}
   double nr=0;for(int i=0;i<N;i++)nr+=v[i]*v[i];nr=sqrt(nr);for(int i=0;i<N;i++)v[i]/=nr;if(it>=nt)sum[kk]+=log(nr);}
  if(it>=nt)for(int i=0;i<N;i++){if(s[i]>mx[i])mx[i]=s[i];if(s[i]<mn[i])mn[i]=s[i];}
 }
 printf("LE %.4f %.4f %.4f %.4f | %g %g %g %g %g %g %g %g %g | rng %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f\n",sum[0]/T,sum[1]/T,sum[2]/T,sum[3]/T,k,k2,r,d,q1,al,be,q3,c0,
  mn[0],mx[0],mn[1],mx[1],mn[2],mx[2],mn[3],mx[3]);
 return 0;}

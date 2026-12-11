/* largest conditional Lyapunov exponent of closed-loop error linearization: e' = (J(x(t)) - K1 B B^T) e */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#define N 4
static double a=16,b=0.5,c=10,H=6,m=18,n=5,K=3.7,R=22,BE=-10,D=1.3,K1;
static void f(const double*x,double*o){o[0]=-a*x[0]+b*x[1]*x[2]-K*x[1]*x[3];o[1]=c*x[1]-H*x[0]*x[2]+R*x[3];o[2]=m*x[1]*x[1]-n*x[2];o[3]=-D*x[3]+(H/b)*K*x[0]*x[1]+BE*x[1];}
static void jac(const double*x,double J[N][N]){double g=H/b;
 J[0][0]=-a;J[0][1]=b*x[2]-K*x[3];J[0][2]=b*x[1];J[0][3]=-K*x[1];J[1][0]=-H*x[2];J[1][1]=c-K1;J[1][2]=-H*x[0];J[1][3]=R;
 J[2][0]=0;J[2][1]=2*m*x[1];J[2][2]=-n;J[2][3]=0;J[3][0]=g*K*x[1];J[3][1]=g*K*x[0]+BE;J[3][2]=0;J[3][3]=-D;}
static void F(const double*s,double*ds){f(s,ds);double J[N][N];jac(s,J);for(int i=0;i<N;i++){double v=0;for(int j=0;j<N;j++)v+=J[i][j]*s[N+j];ds[N+i]=v;}}
int main(int argc,char**argv){K1=atof(argv[1]);double h=atof(argv[2]),T=400;
 double s[8]={0.1,0.2,0.3,0.1,1,1,1,1},k1[8],k2[8],k3[8],k4[8],t[8];
 for(long i=0;i<(long)(100/0.0005);i++){double x[4];memcpy(x,s,32);double q1[4],q2[4],q3[4],q4[4],tt[4];double hh=0.0005;
  f(x,q1);for(int j=0;j<4;j++)tt[j]=x[j]+0.5*hh*q1[j];f(tt,q2);for(int j=0;j<4;j++)tt[j]=x[j]+0.5*hh*q2[j];f(tt,q3);for(int j=0;j<4;j++)tt[j]=x[j]+hh*q3[j];f(tt,q4);
  for(int j=0;j<4;j++)s[j]=x[j]+hh/6*(q1[j]+2*q2[j]+2*q3[j]+q4[j]);}
 double sum=0;long nT=(long)(T/h);
 for(long i=0;i<nT;i++){F(s,k1);for(int j=0;j<8;j++)t[j]=s[j]+0.5*h*k1[j];F(t,k2);for(int j=0;j<8;j++)t[j]=s[j]+0.5*h*k2[j];F(t,k3);for(int j=0;j<8;j++)t[j]=s[j]+h*k3[j];F(t,k4);
  for(int j=0;j<8;j++)s[j]+=h/6*(k1[j]+2*k2[j]+2*k3[j]+k4[j]);double nr=0;for(int j=4;j<8;j++)nr+=s[j]*s[j];nr=sqrt(nr);for(int j=4;j<8;j++)s[j]/=nr;sum+=log(nr);}
 printf("%g %.5f\n",K1,sum/T);return 0;}

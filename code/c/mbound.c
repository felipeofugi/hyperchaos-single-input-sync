#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static double a=16,b=0.5,c=10,H=6,m=18,n=5,K=3.7,R=22,BE=-10,D=1.3,DS=1.0; static double ph[4];
static void f(double t,const double*x,double*o){
 o[0]=-a*x[0]+b*x[1]*x[2]-K*x[1]*x[3]+DS*0.20*sin(3.0*t+ph[0]);
 o[1]= c*x[1]-H*x[0]*x[2]+R*x[3]+DS*0.30*cos(2.0*t+ph[1]);
 o[2]= m*x[1]*x[1]-n*x[2]+DS*0.50*sin(1.0*t+0.3+ph[2]);
 o[3]=-D*x[3]+(H/b)*K*x[0]*x[1]+BE*x[1]+DS*0.20*cos(5.0*t+ph[3]);}
int main(int argc,char**argv){int seed=atoi(argv[1]);DS=atof(argv[2]);srand(seed);
 for(int i=0;i<4;i++)ph[i]=6.283*rand()/(double)RAND_MAX;
 double x[4]={0.1+0.5*(rand()/(double)RAND_MAX-0.5),0.2+4*(rand()/(double)RAND_MAX-0.5),10*rand()/(double)RAND_MAX,2*(rand()/(double)RAND_MAX-0.5)};
 double h=0.0005,mx[4]={0},mn[4]={1e9,1e9,1e9,1e9},Mx[4]={-1e9,-1e9,-1e9,-1e9};
 for(long i=0;i<(long)(2100/h);i++){double t=i*h,k1[4],k2[4],k3[4],k4[4],tt[4];
  f(t,x,k1);for(int j=0;j<4;j++)tt[j]=x[j]+0.5*h*k1[j];f(t+h/2,tt,k2);for(int j=0;j<4;j++)tt[j]=x[j]+0.5*h*k2[j];
  f(t+h/2,tt,k3);for(int j=0;j<4;j++)tt[j]=x[j]+h*k3[j];f(t+h,tt,k4);for(int j=0;j<4;j++)x[j]+=h/6*(k1[j]+2*k2[j]+2*k3[j]+k4[j]);
  if(t>100)for(int j=0;j<4;j++){if(x[j]<mn[j])mn[j]=x[j];if(x[j]>Mx[j])Mx[j]=x[j];}}
 printf("%d %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",seed,mn[0],Mx[0],mn[1],Mx[1],mn[2],Mx[2],mn[3],Mx[3]);return 0;}

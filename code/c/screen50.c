/* Screening of the 50 systems of Singh & Roy (2018) as printed in Tables 4-6.
   Lyapunov spectrum by Benettin/QR with RK4 and finite-difference Jacobian. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#define N 3
static double sgn(double v){return (v>0)-(v<0);}
static void f(int id,const double *s,double *d){
  double x=s[0],y=s[1],z=s[2];
  switch(id){
  case 1: d[0]=10*(y-x); d[1]=28*x-y-x*z; d[2]=-2.667*z+x*y; break;
  case 2: d[0]=-y-z; d[1]=x+0.2*y; d[2]=0.2+z*(x-5.7); break;
  case 3: d[0]=35*(y-x); d[1]=-7*x+28*y-x*z; d[2]=-3*z+x*y; break;
  case 4: d[0]=36*(y-x); d[1]=20*y-x*z; d[2]=-3*z+x*y; break;
  case 5: d[0]=16*(y-x); d[1]=45.92*x-y-x*z; d[2]=-4*z+x*y; break;
  case 6: d[0]=10*(y-x); d[1]=142*x-y-x*z; d[2]=-2.667*z+x*y; break;
  case 7: d[0]=10*(y-x); d[1]=40*x-x*z; d[2]=-2.5*z+4*x*x; break; /* Liu: 4x1^2 (table prints 4x2^2) */
  case 8: d[0]=35*(y-x+y*z); d[1]=14*y-x*z; d[2]=-5*z+x*y; break;
  case 9: d[0]=2.1*(y-x); d[1]=30*x-y-x*z; d[2]=x*y-0.6*z; break;
  case 10: d[0]=20*(y-x); d[1]=14*x+10.6*y-x*z; d[2]=-2.8*z+x*x; break;
  case 11: d[0]=10*(y-x); d[1]=16*x-x*z; d[2]=x*y-z; break;
  case 12: d[0]=40*(y-x)+0.16*x*z; d[1]=55*x+20*y-x*z; d[2]=-0.65*x*x+x*y+1.83*z; break;
  case 13: d[0]=4.6*x+y-y*z; d[1]=-12*y-z+x*z; d[2]=-x-5*z+x*y; break;
  case 15: d[0]=5*(y-x); d[1]=55*x-5*x*z; d[2]=x*y-2*z; break;
  case 16: d[0]=-5*x+5*y; d[1]=-x*z; d[2]=-90+x*y; break;
  case 17: d[0]=-x-y*y; d[1]=2.5*y-4*x*z; d[2]=-5*z+4*x*y; break;
  case 18: d[0]=y-3*x+2.7*y*z; d[1]=4.7*y-x*z+z; d[2]=-9*z+2*x*y; break;
  case 19: d[0]=-x-1.5*y+y*z; d[1]=2.5*y-x*z; d[2]=-4.9*z+x*y; break;
  case 20: d[0]=10*(y-x); d[1]=16*x-x*z; d[2]=-2.66*z+x*y; break;
  case 21: d[0]=60*(y-x)+0.4*x*z; d[1]=-35*x+25*y-x*z; d[2]=-0.65*x*x+0.83*z+x*y; break;
  case 22: d[0]=y-x; d[1]=0.5*y-x*z; d[2]=x*y-0.5; break;
  case 23: d[0]=-y; d[1]=x+z; d[2]=2*y*y+x*z-0.35; break;
  case 24: d[0]=10*(y-x); d[1]=6*y-x*z; d[2]=-3*z+y*y; break;
  case 25: d[0]=y-x; d[1]=z*tanh(x); d[2]=-60+y*z+fabs(y); break;
  case 26: d[0]=-16*x+0.5*y*z; d[1]=10*y-6*x*z; d[2]=-5*z+18*y; break; /* as printed (linear 18x2) */
  case 27: d[0]=30*(y-x); d[1]=15*y+x*y; d[2]=-11*z-x*x; break; /* as printed */
  case 28: d[0]=-3*x+y*z-y*y; d[1]=5*y-x*z+16*z; d[2]=x*y-10*z; break;
  case 29: d[0]=10*(y-x)+y*z*z; d[1]=5*x-x*z*z; d[2]=-6*x*x-5*z; break;
  case 30: d[0]=10*(y-x); d[1]=-7*y-x*z; d[2]=-50+x*y-0.2*x*x; break;
  case 31: d[0]=log(0.1+exp(y-x)); d[1]=x*z; d[2]=0.25-x*y; break;
  case 32: d[0]=y; d[1]=z-0.5*y; d[2]=-6*x-2.85*y-0.5*z+3*x*x; break;
  case 33: d[0]=-y*y-z*z-0.25*x+2; d[1]=x*y-4*x*z-y+1; d[2]=4*x*y+x*z-z; break;
  case 34: d[0]=14*y; d[1]=-z*sgn(x)-1.0*y; d[2]=3*x*x-1; break; /* c=1 */
  case 35: d[0]=-x+2*y; d[1]=9*x-x*z; d[2]=x*y-z; break;
  case 36: d[0]=-16*x+0.5*y*z; d[1]=10*y-6*x*z; d[2]=18*y*y-5*z; break;
  case 37: d[0]=6*(y-x); d[1]=9*x-x*z; d[2]=x*y-z; break;
  case 38: d[0]=-2.667*x-y*y; d[1]=10*(z-y); d[2]=x*y-z+27.3*y; break;
  case 39: d[0]=19*y-20*x-z; d[1]=20*x+8*y-20*x*z; d[2]=5*x*y-8.5*z+x*(z-8); break;
  case 40: d[0]=-18*x+5*y; d[1]=10*y-2*x*z; d[2]=-z+5*y*y; break;
  case 41: d[0]=y-0.6*x+3*x*z; d[1]=-10*x*z-0.3*x+y*z+1; d[2]=1+x*y; break;
  case 42: d[0]=1.8*y-1.8*x; d[1]=-7.2*y+x*z+0.02*z; d[2]=2.7*z+x*x*x*y-0.07*z*z; break;
  case 43: d[0]=-2*x+10*y*z; d[1]=-6*y*y*y+3*x*z; d[2]=3*z-x*y; break;
  case 45: d[0]=5*(y-x); d[1]=2*x*z*(z*z-9); d[2]=1-x*y; break;
  case 46: d[0]=y*(z-1.3); d[1]=-x*(z+1.3); d[2]=-y*(1.3*x-y)-4*(z-1.3); break;
  case 47: d[0]=40*(y-x)+0.16*x*z; d[1]=55*x+12*y-x*z; d[2]=24-0.65*x*x+x*y+2*z; break;
  case 48: d[0]=30*(y-x)+14*y*z; d[1]=14*y-x*z*z; d[2]=-4.5*z+x*y; break;
  case 49: d[0]=-y; d[1]=-z; d[2]=-x-0.7*z+0.00038*sinh(y); break;
  case 50: d[0]=-z*z+7; d[1]=x*x-z*z+1; d[2]=x*x-y*y+z*z; break;
  case 51: d[0]=32*y-33*x-z; d[1]=46.6*x+12*y-10*x*z; d[2]=10*x*y-6*z+x*(z-11); break; /* mode 1, r=45.6 */
  default: d[0]=d[1]=d[2]=0;
  }
}
static void jac(int id,const double *x,double J[N][N]){
  double xp[N],xm[N],fp[N],fm[N];
  for(int j=0;j<N;j++){
    double e=1e-6*(1+fabs(x[j]));
    memcpy(xp,x,sizeof xp); memcpy(xm,x,sizeof xm); xp[j]+=e; xm[j]-=e;
    f(id,xp,fp); f(id,xm,fm);
    for(int i=0;i<N;i++) J[i][j]=(fp[i]-fm[i])/(2*e);
  }
}
/* combined RHS: state + N tangent vectors (column-major in V[k][i]) */
static void F(int id,const double *s,double *ds){
  f(id,s,ds); double J[N][N]; jac(id,s,J);
  for(int k=0;k<N;k++) for(int i=0;i<N;i++){double a=0; for(int j=0;j<N;j++) a+=J[i][j]*s[N+k*N+j]; ds[N+k*N+i]=a;}
}
int main(int argc,char**argv){
  int id=atoi(argv[1]); double h=argc>2?atof(argv[2]):0.002; double Ttr=argc>3?atof(argv[3]):100; double T=argc>4?atof(argv[4]):600;
  double x0[3]={1,2,4}; if(argc>7){x0[0]=atof(argv[5]);x0[1]=atof(argv[6]);x0[2]=atof(argv[7]);}
  const int M=N+N*N; double s[M],k1[M],k2[M],k3[M],k4[M],tmp[M];
  memset(s,0,sizeof s); for(int i=0;i<N;i++) s[i]=x0[i]; for(int k=0;k<N;k++) s[N+k*N+k]=1;
  double sum[N]={0}; long nst=(long)((Ttr+T)/h), ntr=(long)(Ttr/h); double mx[N]={-1e300,-1e300,-1e300}, mn[N]={1e300,1e300,1e300};
  for(long n=0;n<nst;n++){
    F(id,s,k1); for(int i=0;i<M;i++) tmp[i]=s[i]+0.5*h*k1[i];
    F(id,tmp,k2); for(int i=0;i<M;i++) tmp[i]=s[i]+0.5*h*k2[i];
    F(id,tmp,k3); for(int i=0;i<M;i++) tmp[i]=s[i]+h*k3[i];
    F(id,tmp,k4); for(int i=0;i<M;i++) s[i]+=h/6*(k1[i]+2*k2[i]+2*k3[i]+k4[i]);
    if(!isfinite(s[0])||fabs(s[0])>1e8||fabs(s[1])>1e8||fabs(s[2])>1e8){printf("%d DIVERGED t=%.2f\n",id,n*h);return 0;}
    /* Gram-Schmidt */
    for(int k=0;k<N;k++){
      double *v=&s[N+k*N];
      for(int q=0;q<k;q++){double *u=&s[N+q*N]; double d=0; for(int i=0;i<N;i++) d+=v[i]*u[i]; for(int i=0;i<N;i++) v[i]-=d*u[i];}
      double nr=0; for(int i=0;i<N;i++) nr+=v[i]*v[i]; nr=sqrt(nr); for(int i=0;i<N;i++) v[i]/=nr;
      if(n>=ntr) sum[k]+=log(nr);
    }
    if(n>=ntr) for(int i=0;i<N;i++){if(s[i]>mx[i])mx[i]=s[i]; if(s[i]<mn[i])mn[i]=s[i];}
  }
  printf("%d LE= %.4f %.4f %.4f | range x[%.2f,%.2f] y[%.2f,%.2f] z[%.2f,%.2f]\n",id,sum[0]/T,sum[1]/T,sum[2]/T,mn[0],mx[0],mn[1],mx[1],mn[2],mx[2]);
  return 0;
}

/* Hyperchaotic gyroscopic extension of system 36 (Li-Li-Tong / Gholizadeh) and
   underactuated synchronization with measurement noise and disturbances.
   x1' = -a x1 + b x2 x3 - k x2 x4
   x2' =  c x2 - h x1 x3 + r x4
   x3' =  m x2^2 - n x3
   x4' = -d x4 + (h/b) k x1 x2 + be x2
 Modes:
   le    k r be d Ttr T h out        -> LE history (t, L1..L4) every 1 t.u.
   traj  k r be d Ttr T h stride out -> trajectory
   bif   k be d rmin rmax nr out      -> local maxima of x2 and LE spectrum vs r
   sync  out K1 K3 etabar Ts T h stride seed scale_dist  -> synchronization run
*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define N 4
static double a=16,b=0.5,c=10,H=6,m=18,n=5,K=3.7,R=22,BE=-10,D=1.3;
static void f(const double*x,double*o){
  o[0]=-a*x[0]+b*x[1]*x[2]-K*x[1]*x[3];
  o[1]= c*x[1]-H*x[0]*x[2]+R*x[3];
  o[2]= m*x[1]*x[1]-n*x[2];
  o[3]=-D*x[3]+(H/b)*K*x[0]*x[1]+BE*x[1];}
static void jac(const double*x,double J[N][N]){double g=H/b;
  J[0][0]=-a; J[0][1]=b*x[2]-K*x[3]; J[0][2]=b*x[1]; J[0][3]=-K*x[1];
  J[1][0]=-H*x[2]; J[1][1]=c; J[1][2]=-H*x[0]; J[1][3]=R;
  J[2][0]=0; J[2][1]=2*m*x[1]; J[2][2]=-n; J[2][3]=0;
  J[3][0]=g*K*x[1]; J[3][1]=g*K*x[0]+BE; J[3][2]=0; J[3][3]=-D;}
static void FV(const double*s,double*ds){f(s,ds);double J[N][N];jac(s,J);
  for(int q=0;q<N;q++)for(int i=0;i<N;i++){double v=0;for(int j=0;j<N;j++)v+=J[i][j]*s[N+q*N+j];ds[N+q*N+i]=v;}}
static void rk4v(double*s,double h){const int M=N+N*N;double k1[M],k2[M],k3[M],k4[M],t[M];
  FV(s,k1);for(int i=0;i<M;i++)t[i]=s[i]+0.5*h*k1[i];FV(t,k2);for(int i=0;i<M;i++)t[i]=s[i]+0.5*h*k2[i];
  FV(t,k3);for(int i=0;i<M;i++)t[i]=s[i]+h*k3[i];FV(t,k4);for(int i=0;i<M;i++)s[i]+=h/6*(k1[i]+2*k2[i]+2*k3[i]+k4[i]);}
static void gs(double*s,double*lg){for(int q=0;q<N;q++){double*v=&s[N+q*N];
  for(int p=0;p<q;p++){double*u=&s[N+p*N];double dd=0;for(int i=0;i<N;i++)dd+=v[i]*u[i];for(int i=0;i<N;i++)v[i]-=dd*u[i];}
  double nr=0;for(int i=0;i<N;i++)nr+=v[i]*v[i];nr=sqrt(nr);for(int i=0;i<N;i++)v[i]/=nr;lg[q]=log(nr);}}
static void initv(double*s,const double*x0){memset(s,0,sizeof(double)*(N+N*N));for(int i=0;i<N;i++)s[i]=x0[i];for(int q=0;q<N;q++)s[N+q*N+q]=1;}
static void rk4(double*x,double h,void(*g)(const double*,double*)){double k1[N],k2[N],k3[N],k4[N],t[N];
  g(x,k1);for(int i=0;i<N;i++)t[i]=x[i]+0.5*h*k1[i];g(t,k2);for(int i=0;i<N;i++)t[i]=x[i]+0.5*h*k2[i];
  g(t,k3);for(int i=0;i<N;i++)t[i]=x[i]+h*k3[i];g(t,k4);for(int i=0;i<N;i++)x[i]+=h/6*(k1[i]+2*k2[i]+2*k3[i]+k4[i]);}
/* ---------- synchronization ---------- */
static double K1g,K3g,ETA,Ts,DS=1.0; static int NTYPE=0; static double eta_cur=0; static unsigned long long rs=88172645463325252ULL;
static double urand(){rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;return (rs>>11)*(1.0/9007199254740992.0);}
/* disturbances (bounded): master and slave */
static void dist_m(double t,double*dm){dm[0]=DS*0.20*sin(3.0*t); dm[1]=DS*0.30*cos(2.0*t); dm[2]=DS*0.50*sin(1.0*t+0.3); dm[3]=DS*0.20*cos(5.0*t);}
static void dist_s(double t,double*ds){ds[0]=DS*0.30*cos(4.0*t); ds[1]=DS*(0.20*sin(7.0*t)+0.20*sin(1.3*t)); ds[2]=DS*0.40*cos(2.5*t); ds[3]=DS*0.30*sin(3.3*t+1.0);}
/* state z = [x(4), y(4)], time-dependent RHS; noise is ZOH (held over each step) */
static double Ucur;
static void syncrhs(double t,const double*z,double*dz){double fx[N],fy[N],dm[N],dsv[N];
  f(z,fx); f(z+N,fy); dist_m(t,dm); dist_s(t,dsv);
  double x2t=z[1]+eta_cur;           /* measured master signal */
  double et=z[N+1]-x2t;              /* e2 tilde = y2 - x2 measured */
  double u=-K1g*et-K3g*et*et*et; Ucur=u;
  for(int i=0;i<N;i++){dz[i]=fx[i]+dm[i]; dz[N+i]=fy[i]+dsv[i];}
  dz[N+1]+=u;}
static void rk4t(double*z,double t,double h){const int M=2*N;double k1[M],k2[M],k3[M],k4[M],tt[M];
  syncrhs(t,z,k1);for(int i=0;i<M;i++)tt[i]=z[i]+0.5*h*k1[i];syncrhs(t+0.5*h,tt,k2);for(int i=0;i<M;i++)tt[i]=z[i]+0.5*h*k2[i];
  syncrhs(t+0.5*h,tt,k3);for(int i=0;i<M;i++)tt[i]=z[i]+h*k3[i];syncrhs(t+h,tt,k4);for(int i=0;i<M;i++)z[i]+=h/6*(k1[i]+2*k2[i]+2*k3[i]+k4[i]);}

int main(int argc,char**argv){
  const char*mode=argv[1];
  if(!strcmp(mode,"le")){K=atof(argv[2]);R=atof(argv[3]);BE=atof(argv[4]);D=atof(argv[5]);
    double Ttr=atof(argv[6]),T=atof(argv[7]),h=atof(argv[8]);FILE*fo=fopen(argv[9],"w");
    double x0[N]={0.1,0.2,0.3,0.1},s[N+N*N],lg[N],sum[N]={0};initv(s,x0);
    long ntr=(long)(Ttr/h),nT=(long)(T/h),per=(long)(1.0/h);
    for(long i=0;i<ntr;i++){rk4v(&s[0],h);gs(s,lg);}
    for(long i=1;i<=nT;i++){rk4v(s,h);gs(s,lg);for(int q=0;q<N;q++)sum[q]+=lg[q];
      if(i%per==0){double t=i*h;fprintf(fo,"%.3f %.6f %.6f %.6f %.6f\n",t,sum[0]/t,sum[1]/t,sum[2]/t,sum[3]/t);}}
    fclose(fo);printf("LE %.5f %.5f %.5f %.5f\n",sum[0]/T,sum[1]/T,sum[2]/T,sum[3]/T);return 0;}
  if(!strcmp(mode,"traj")){K=atof(argv[2]);R=atof(argv[3]);BE=atof(argv[4]);D=atof(argv[5]);
    double Ttr=atof(argv[6]),T=atof(argv[7]),h=atof(argv[8]);long st=atol(argv[9]);FILE*fo=fopen(argv[10],"w");
    double x[N]={0.1,0.2,0.3,0.1}; if(argc>14)for(int i=0;i<N;i++)x[i]=atof(argv[11+i]);
    for(long i=0;i<(long)(Ttr/h);i++)rk4(x,h,f);
    for(long i=0;i<=(long)(T/h);i++){if(i%st==0)fprintf(fo,"%.5f %.6f %.6f %.6f %.6f\n",i*h,x[0],x[1],x[2],x[3]);rk4(x,h,f);}
    fclose(fo);return 0;}
  if(!strcmp(mode,"bif")){K=atof(argv[2]);BE=atof(argv[3]);D=atof(argv[4]);double r0=atof(argv[5]),r1=atof(argv[6]);int nr=atoi(argv[7]);
    FILE*fo=fopen(argv[8],"w");FILE*fl=fopen(argv[9],"w");double h=0.0005;
    double x0[N]={0.1,0.2,0.3,0.1};
    for(int ir=0;ir<nr;ir++){R=r0+(r1-r0)*ir/(nr-1.0);
      double s[N+N*N],lg[N],sum[N]={0};initv(s,x0);
      for(long i=0;i<(long)(150/h);i++){rk4v(s,h);gs(s,lg);}
      double p2=s[1],p1=s[1];long nT=(long)(250/h);int cnt=0;
      for(long i=0;i<nT;i++){rk4v(s,h);gs(s,lg);for(int q=0;q<N;q++)sum[q]+=lg[q];
        if(p1>p2&&p1>s[1]&&cnt<400){fprintf(fo,"%.4f %.5f\n",R,p1);cnt++;} p2=p1;p1=s[1];}
      fprintf(fl,"%.4f %.5f %.5f %.5f %.5f\n",R,sum[0]/250,sum[1]/250,sum[2]/250,sum[3]/250);
      for(int i=0;i<N;i++)x0[i]=s[i]; /* continuation */
    }
    fclose(fo);fclose(fl);return 0;}
  if(!strcmp(mode,"sync")){FILE*fo=fopen(argv[2],"w");K1g=atof(argv[3]);K3g=atof(argv[4]);ETA=atof(argv[5]);Ts=atof(argv[6]);
    double T=atof(argv[7]),h=atof(argv[8]);long st=atol(argv[9]);rs^=(unsigned long long)atol(argv[10])*2654435761ULL;DS=atof(argv[11]);
    double ton=argc>12?atof(argv[12]):0.0; /* control switched on at t=ton */
    NTYPE=argc>13?atoi(argv[13]):0; /* 0 uniform ZOH, 1 constant +eta, 2 sinusoid 5 Hz */
    double z[2*N]={0.1,0.2,0.3,0.1, -1.5,4.0,20.0,-3.0};
    /* master transient to reach attractor */
    {double x[N]={0.1,0.2,0.3,0.1};for(long i=0;i<(long)(50/0.0005);i++)rk4(x,0.0005,f);for(int i=0;i<N;i++)z[i]=x[i];}
    if(argc>14){ unsigned long long sv=rs; rs=(unsigned long long)atol(argv[14])*6364136223846793005ULL+1442695040888963407ULL; if(!rs)rs=1;
      for(int q=0;q<20;q++)urand(); z[4]=4*(urand()-0.5); z[5]=30*(urand()-0.5); z[6]=250*urand(); z[7]=30*(urand()-0.5); rs=sv; }
    double nexts=0; long nst=(long)(T/h); double Kon=K1g,K3on=K3g;
    double emax[N]={0},umax=0,etamax=0;
    for(long i=0;i<=nst;i++){double t=i*h;
      if(NTYPE==0){if(t>=nexts){eta_cur=ETA*(2*urand()-1);nexts+=Ts;}} else if(NTYPE==1){eta_cur=ETA;} else {eta_cur=ETA*sin(2*M_PI*5.0*t);}
      if(t<ton){K1g=0;K3g=0;}else{K1g=Kon;K3g=K3on;}
      if(i%st==0){double dz[2*N];syncrhs(t,z,dz);
        fprintf(fo,"%.5f %.6e %.6e %.6e %.6e %.6e %.5f %.5f %.5f %.5f %.5f %.6e\n",t,z[4]-z[0],z[5]-z[1],z[6]-z[2],z[7]-z[3],Ucur,z[0],z[1],z[2],z[3],z[5],eta_cur);}
      rk4t(z,t,h);
      if(!isfinite(z[4])){printf("DIVERGED t=%g\n",t);break;}
    }
    fclose(fo);return 0;}
  fprintf(stderr,"unknown mode\n");return 1;}

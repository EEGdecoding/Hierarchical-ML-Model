function [R,C] = make_synthetic_example(n,seed)
% Simulation from independent pseudorandom draws; no patient data are used.
if nargin<1;n=10;end
if nargin<2;seed=731021;end
assert(n>=7);rng(seed,'twister');
nr=17;nc=121;nb=5;z=randn(n,1);
xr=-.7+.12*randn(n,nr,nb);xc=-.7+.18*randn(n,nc,nb);
xr(:,1,1)=xr(:,1,1)+.18*z;
xc(:,1,1)=xc(:,1,1)+.10*z;
[~,order]=sort(z+.25*randn(n,1));y=zeros(n,1);y(order)=linspace(10,90,n)';
ids=compose("SIM_%03d",(1:n)');
bands=["Rel_Delta","Rel_Theta","Rel_Alpha","Rel_Beta","Rel_Gamma"];
R=struct('X_roi',xr,'subjIDs',ids,'roiNames',compose("ROI_%02d",(1:nr)'),...
 'featNames',bands,'pctHAMD',y);
C=struct('X_chan',xc,'subjIDs',ids,'chanNames',compose("CH_%03d",(1:nc)'),...
 'featNames',bands,'pctHAMD',y);
end

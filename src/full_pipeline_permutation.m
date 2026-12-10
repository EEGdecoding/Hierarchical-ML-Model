function P = full_pipeline_permutation(roi_source, chan_source, model_cfg, perm_cfg)
% Refit all nested LOSO selections/fits in every outcome permutation.
% Default:5000 permutations; two-sided Pearson r and, if enabled, one-sided
% balanced accuracy. Uses plus-one p values. This native reference is slow.
% Optional perm_cfg.indices supplies B-by-N one-based permutation indices;
% otherwise MATLAB Twister indices are generated at the supplied seed.
if nargin<3||isempty(model_cfg);model_cfg=struct();end
if nargin<4||isempty(perm_cfg);perm_cfg=struct();end
if ~isfield(perm_cfg,'n_perm');perm_cfg.n_perm=5000;end
if ~isfield(perm_cfg,'seed');perm_cfg.seed=20261121;end
if ~isfield(perm_cfg,'verbose');perm_cfg.verbose=true;end
B=perm_cfg.n_perm;assert(isscalar(B)&&B>=1&&B==floor(B));
observed=train_hierarchical_model(roi_source,chan_source,model_cfg);
assert(all(isfinite(observed.pred_fused)) && isfinite(observed.r), ...
    'Full-pipeline testing requires a finite observed correlation and a prediction for every participant.');
[xr,rid,rnames,rf,yr]=load_roi_cube(roi_source);
[xc,cid,cnames,cf,yc]=load_channel_cube(chan_source);
[~,rk]=normalize_subject_ids(rid,size(xr,1),"Sub");
[~,ck]=normalize_subject_ids(cid,size(xc,1),"Sub");
keys=normalize_string_keys(observed.subjIDs);
[ok,ir]=ismember(keys,rk);assert(all(ok));[ok,ic]=ismember(keys,ck);assert(all(ok));
y=observed.y_true(:);n=numel(y);assert(max(abs(y-yr(ir)))<1e-8);
assert(max(abs(y-yc(ic)))<1e-8);
R=struct('X_roi',xr(ir,:,:),'subjIDs',observed.subjIDs,'roiNames',rnames,'featNames',rf,'pctHAMD',y);
C=struct('X_chan',xc(ic,:,:),'subjIDs',observed.subjIDs,'chanNames',cnames,'featNames',cf,'pctHAMD',y);
if isfield(perm_cfg,'indices')
    ix=perm_cfg.indices;assert(isequal(size(ix),[B n]));
    assert(isequal(sort(ix,2),repmat(1:n,B,1)),'Each index row must be a permutation of1:N.');
else
    rng(perm_cfg.seed,'twister');ix=zeros(B,n);
    for k=1:B;ix(k,:)=randperm(n);end
end
cfg=model_cfg;cfg.verbose=false;
do_class=isfield(observed,'classification');null_r=nan(B,1);null_ba=nan(B,1);
for k=1:B
    yp=y(ix(k,:));yp=yp(:);R.pctHAMD=yp;C.pctHAMD=yp;
    fitted=train_hierarchical_model(R,C,cfg);
    assert(all(isfinite(fitted.pred_fused)),'A permutation failed; none may be silently dropped.');
    null_r(k)=corr(yp,fitted.pred_fused,'Type','Pearson');
    assert(isfinite(null_r(k)),'Nonfinite null correlation.');
    if do_class;null_ba(k)=fitted.classification.balanced_accuracy;end
    if perm_cfg.verbose;fprintf('Full-pipeline permutation %d/%d\n',k,B);end
end
P=struct('observed',observed,'n_perm',B,'seed',perm_cfg.seed,...
 'rng_algorithm','MATLAB Twister, or explicitly supplied indices',...
 'null_r',null_r,'p_r_two_sided',(1+sum(abs(null_r)>=abs(observed.r)))/(B+1),...
 'valid_permutations',B,'failed_permutations',0);
if do_class
    P.null_balanced_accuracy=null_ba;
    P.p_balanced_accuracy_one_sided=(1+sum(null_ba>=observed.classification.balanced_accuracy-1e-12))/(B+1);
end
end

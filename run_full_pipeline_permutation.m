function P = run_full_pipeline_permutation(roi_mat,chan_mat,outdir,n_perm)
% Native MATLAB entry for user-supplied private feature cubes.
% Keep the inputs and generated outputs outside the public repository.
% Example: P=run_full_pipeline_permutation(roi_mat,chan_mat,outdir,5000).
here=fileparts(mfilename('fullpath'));addpath(fullfile(here,'src'));
if nargin<4;n_perm=5000;end
assert(nargin>=3,'Supply ROI/channel MAT paths and a private output directory.');
if ~isfolder(outdir);mkdir(outdir);end
P=full_pipeline_permutation(roi_mat,chan_mat,struct('verbose',true,'classify',true),...
 struct('n_perm',n_perm,'seed',20261121,'verbose',true));
save(fullfile(outdir,'full_pipeline_permutation.mat'),'P','-v7.3');
writetable(P.observed.per_fold,fullfile(outdir,'outer_fold_predictions.csv'));
S=rmfield(P,{'observed','null_r'});
if isfield(S,'null_balanced_accuracy');S=rmfield(S,'null_balanced_accuracy');end
fid=fopen(fullfile(outdir,'permutation_summary.json'),'w');
fprintf(fid,'%s',jsonencode(S,PrettyPrint=true));fclose(fid);
end

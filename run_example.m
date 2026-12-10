%% Train and evaluate the hierarchical EEG model on the simulated example.
% Run from MATLAB with the Statistics and Machine Learning Toolbox installed.
% OUT remains in the workspace for inspection after the script finishes.
repo_dir = fileparts(mfilename('fullpath'));
addpath(fullfile(repo_dir, 'src'));
roi_mat = fullfile(repo_dir, 'example_data', 'roi_feature_cube_example.mat');
chan_mat = fullfile(repo_dir, 'example_data', 'channel_feature_cube_example.mat');
out_dir = fullfile(repo_dir, 'example_output');

%% Nested leave-one-subject-out prediction and classification
cfg = struct('verbose', true, 'classify', true);
OUT = train_hierarchical_model(roi_mat, chan_mat, cfg);

%% Report and export the example results
fprintf('\nSimulated example (n = %d)\n', numel(OUT.y_true));
fprintf('Out-of-fold Pearson r = %.3f, RMSE = %.3f, MAE = %.3f, R^2 = %.3f\n', ...
    OUT.r, OUT.RMSE, OUT.MAE, OUT.R2);
fprintf('Balanced accuracy = %.3f (sensitivity = %.3f, specificity = %.3f)\n', ...
    OUT.classification.balanced_accuracy, OUT.classification.sensitivity, ...
    OUT.classification.specificity);

if ~isfolder(out_dir)
    mkdir(out_dir);
end
writetable(OUT.per_fold, fullfile(out_dir, 'example_per_fold_predictions.csv'));
writetable(OUT.channel_stability, fullfile(out_dir, 'example_channel_stability.csv'));
make_signature_scatter(OUT.pred_fused, OUT.y_true, ...
    fullfile(out_dir, 'example_prediction_scatter.png'), OUT.r, NaN, 'Simulated example');
fprintf('Example results written to %s\n', out_dir);

function C = classify_inner_youden(y, scores, inner_scores)
% Same-inner validation predictions learn one threshold per outer training set.
% Internal predictions are conditional on outer-training-selected parameters;
% they are not a further end-to-end tuned cross-fit. No third CV level is used.
y=y(:);scores=scores(:);n=numel(y);response=y>=50;
assert(isequal(size(inner_scores),[n n]));
assert(all(isfinite(scores)),'Every outer test participant needs an OOF score.');
positive=false(n,1);thresholds=nan(n,1);max_J=nan(n,1);
for i=1:n
    tr=true(n,1);tr(i)=false;
    s=inner_scores(i,tr)';r=response(tr);
    assert(all(isfinite(s)),'All selected-model inner validation scores are required.');
    np=sum(r);nn=sum(~r);
    assert(np>0&&nn>0,'Both response classes must occur in each outer training set.');
    candidates=sort(unique(s),'descend');best=-inf;chosen=NaN;
    for j=1:numel(candidates)
        ispos=s>=candidates(j);
        J=sum(ispos&r)/np-sum(ispos&~r)/nn;
        if J>best
            best=J;chosen=candidates(j);
        end
    end
    thresholds(i)=chosen;max_J(i)=best;positive(i)=scores(i)>=chosen;
end
tp=sum(positive&response);tn=sum(~positive&~response);
fp=sum(positive&~response);fn=sum(~positive&response);
C=struct('thresholds',thresholds,'training_J',max_J,'positive',positive,...
 'TP',tp,'TN',tn,'FP',fp,'FN',fn,'accuracy',(tp+tn)/n,...
 'sensitivity',tp/(tp+fn),'specificity',tn/(tn+fp),...
 'balanced_accuracy',.5*(tp/(tp+fn)+tn/(tn+fp)));
C.PPV=tp/max(tp+fp,1);C.NPV=tn/max(tn+fn,1);
end

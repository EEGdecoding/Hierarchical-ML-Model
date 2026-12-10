function [ids, keys] = normalize_subject_ids(raw, n, ~)
% IDs must be provided; matching keys must be unique within each cube.
ids=string(raw(:));
assert(numel(ids)==n && all(strlength(ids)>0),'Provide one nonempty ID per row.');
keys=normalize_string_keys(ids);
assert(numel(unique(keys))==n,'Participant IDs are not unique after normalization.');
end

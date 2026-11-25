function fifth_eigenvalue(input_path, output_path)
% Enclose the fifth smallest eigenvalue of a symmetric interval matrix.
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
local_intlab = fullfile(root, 'certificate', 'INTLAB', 'Intlab_V14.1');
if ~exist('verifysymeigall', 'file') && isfile(fullfile(local_intlab, 'startintlab.m'))
    addpath(local_intlab);
end
if ~exist('verifysymeigall', 'file') && exist('startintlab', 'file')
    startintlab;
end
intlab_available = exist('verifysymeigall', 'file') ~= 0;
save(output_path, 'intlab_available', '-v7');
if ~intlab_available
    return
end

data = load(input_path, 'A_lo', 'A_hi');
assert(isequal(data.A_lo, data.A_lo') && isequal(data.A_hi, data.A_hi'));
A = infsup(data.A_lo, data.A_hi);
setround(0);
M = mid(A);
assert(isequal(M, M') && size(M, 1) >= 5);
lower = sort(inf(verifysymeigall(M)));
assert(isvector(lower) && numel(lower) == size(M, 1) && all(isfinite(lower)));
midpoint_fifth_lower = lower(5);
% For every symmetric S in A, ||S-M||_2 <= ||S-M||_infinity.
matrix_roundoff_upper = max(sup(sum(abs(A - intval(M)), 2)));
assert(isfinite(matrix_roundoff_upper));
fifth_eigenvalue_lower = inf(intval(midpoint_fifth_lower) - intval(matrix_roundoff_upper));
save(output_path, 'intlab_available', 'midpoint_fifth_lower', 'matrix_roundoff_upper', ...
     'fifth_eigenvalue_lower', '-v7');
end

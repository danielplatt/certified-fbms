function inverse_A(input_path, output_path)
% Certify ||A^-1||_2 and the largest eigenvalue of the symmetric inverse.
% J is one fixed symmetric binary64 matrix, interpreted exactly throughout.

folder = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(folder, 'INTLAB', 'Intlab_V14.1'));
startintlab;
data = load(input_path);
A = infsup(data.A_lo, data.A_hi);
dimension = size(A, 1);
assert(size(A, 2) == dimension);

setround(0);
J = inv(mid(A));
J = (J + J') / 2;
E = intval(eye(dimension)) - intval(J) * A;
defect = sup(sqrt(norm(E, 1) * norm(E, inf)));
assert(isfinite(defect) && defect < 1);
norm_J = sup(norm(intval(J), 2));
assert(isfinite(norm_J) && norm_J > 0);
A_inverse_bound = sup(intval(norm_J) / (1 - intval(defect)));
min_singular_lower = inf((1 - intval(defect)) / intval(norm_J));
assert(isfinite(A_inverse_bound) && min_singular_lower > 0);

% Weyl's inequality transfers the verified spectrum of J to A^-1.
% A^-1-J = (I-J*A)*A^-1 gives the perturbation bound below.
J_eigenvalues = verifysymeigall(J);
J_max_eigenvalue_lower = max(inf(J_eigenvalues));
J_max_eigenvalue_upper = max(sup(J_eigenvalues));
A_inverse_error_bound = sup(intval(defect) * intval(norm_J) ...
                            / (1 - intval(defect)));
% A positive diagonal entry proves that symmetric A has positive spectrum.
assert(max(inf(diag(A))) > 0);
A_norm_upper = sup(sqrt(norm(A, 1) * norm(A, inf)));
assert(isfinite(A_norm_upper) && A_norm_upper > 0);
A_inverse_max_eigenvalue_lower = inf(1 / intval(A_norm_upper));
A_inverse_max_eigenvalue_upper = sup(intval(J_max_eigenvalue_upper) ...
                                    + intval(A_inverse_error_bound));
assert(isfinite(A_inverse_max_eigenvalue_upper) ...
       && A_inverse_max_eigenvalue_lower > 0);

save(output_path, 'J', 'norm_J', 'defect', 'A_inverse_bound', ...
     'min_singular_lower', 'dimension', 'J_max_eigenvalue_lower', ...
     'J_max_eigenvalue_upper', 'A_inverse_error_bound', ...
     'A_inverse_max_eigenvalue_lower', 'A_inverse_max_eigenvalue_upper', '-v7');
fprintf('||I-J*A||_2 <= %.12g\n', defect);
fprintf('||A^-1||_2 <= %.12g\n', A_inverse_bound);
fprintf('max sigma(A^-1) in [%.12g, %.12g]\n', ...
        A_inverse_max_eigenvalue_lower, A_inverse_max_eigenvalue_upper);
end

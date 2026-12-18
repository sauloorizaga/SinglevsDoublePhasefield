%% BCP_CS_Single_vs_Double.m
% NEW: Block copolymer (Ohta--Kawasaki), single vs double, with the CS scheme
% (same skeleton and figure style as CH_Coarsening_Single_vs_Double.m).
%
% Model (as in BCP_Single_vs_Double_256.m):
%   u_t = Lap( 2(u^3 - u) - eps^2 Lap u ) - alpha (u - ubar),   F(u) = (u^2-1)^2/2
% CS step (first order, one diagonal division in Fourier space):
%   (1 + dt(eps^2 k^4 + a k^2 + alpha)) hatU^{n+1} = hatU^n - dt k^2 F[2(U^3-U) - aU] + dt alpha ubar delta_0
% a = 2 for this potential is the same as a = 1 for the CH potential (u^2-1)^2/4 (CiCP).
% hat U is advanced directly and never recomputed from U, so the zero mode (mass) is untouched.
%
% Two runs advanced side by side:  (D) double,  (S) single (field, FFTs and operators in fp32).
% Initial data:
%   'R' random    : u0 = ubar + 0.01*rand, rng(1527)     (as in BCP_Single_vs_Double_256.m)
%   'C' symmetric : u0 = ubar + 0.05*[cos x cos 2y cos 3z + cos 3x cos y cos 2z + cos 2x cos 3y cos z]
%
% Runs for the paper:
%   (R) Tf = 100       : single and double stay close
%   (C) Tf = 100, 1000 : round-off breaks the symmetry differently; same morphology at late times?
%
% Plots: isosurfaces (D vs S) + slices of |u_S - u_D|, energy, relative energy rate (EwC style),
%        relative ||u_S - u_D||(t), drift of the mean, S(k) at Tf.

clear; clc;

%% Parameters
IC          = 'R';      % 'R' random or 'C' symmetric
N           = 128;      % grid points per dimension
Tf          = 100;      % final time (1000 for the long symmetric run)
dt          = 0.01;     % time step
epsilon     = 0.1;      % interface parameter
alpha       = 20;       % nonlocal parameter (gyroid)
ubar_offset = 0.25;     % mean composition (gyroid)
a_split     = 2;        % CS parameter (equivalent to a = 1 of the CH runs)
nE          = 10;       % record diagnostics every nE steps
isoLev      = 0.15;     % isosurfaces u = +isoLev (red) and u = -isoLev (blue)

%% Setup (double)
g = gpuDevice;
eps2 = epsilon^2; L = 2*pi; h = L/N; Vol = L^3;
k = gpuArray([0:N/2, -N/2+1:-1]);
[Kx, Ky, Kz] = meshgrid(k, k, k);
k2_D = Kx.^2 + Ky.^2 + Kz.^2;
clear Kx Ky Kz;

if IC == 'R'
    rng(1527, 'twister');
    U_D = gpuArray(0.01*rand(N, N, N) + ubar_offset);
else
    x1 = gpuArray((0:N-1)*h);
    [X, Y, Z] = meshgrid(x1, x1, x1);
    U_D = ubar_offset + 0.05*( cos(X).*cos(2*Y).*cos(3*Z) + cos(3*X).*cos(Y).*cos(2*Z) ...
                             + cos(2*X).*cos(3*Y).*cos(Z) );
    clear X Y Z x1
end
ubar  = gather(mean(U_D(:)));
Mass0 = gather(sum(U_D(:)))*h^3;

[opD.inv_cs, opD.hat_a] = buildOps(k2_D, dt, eps2, a_split, alpha, ubar, N);
opD.k2 = k2_D;

%% Setup (single): same IC and operators cast to fp32
U_S = single(U_D);
opS.k2     = single(k2_D);
opS.inv_cs = single(opD.inv_cs);
opS.hat_a  = single(opD.hat_a);

hatU_D = fftn(U_D);
hatU_S = fftn(U_S);

%% Diagnostics storage
nSteps = round(Tf/dt);
nRec = floor(nSteps/nE) + 1;
t_ax = zeros(nRec,1); E_D = t_ax; E_S32 = t_ax; E_S64 = t_ax;
mErr_D = t_ax; mErr_S = t_ax; dU = t_ax;
iR = 1;
[E_D(1), E_S32(1), E_S64(1), mErr_D(1), mErr_S(1), dU(1)] = ...
    diagnostics(U_D, hatU_D, U_S, hatU_S, opD.k2, eps2, alpha, h, N, Mass0, Vol);

%% Time stepping (both runs side by side)
fprintf('BCP (CS), IC = %s, single vs double, N = %d^3, %d steps\n', IC, N, nSteps);
tic;
for n = 1:nSteps
    [U_D, hatU_D] = csStep(U_D, hatU_D, opD, dt, a_split);
    [U_S, hatU_S] = csStep(U_S, hatU_S, opS, dt, a_split);

    if mod(n, nE) == 0
        iR = iR + 1; t_ax(iR) = n*dt;
        [E_D(iR), E_S32(iR), E_S64(iR), mErr_D(iR), mErr_S(iR), dU(iR)] = ...
            diagnostics(U_D, hatU_D, U_S, hatU_S, opD.k2, eps2, alpha, h, N, Mass0, Vol);
    end
    if mod(n, round(nSteps/20)) == 0
        wait(g);
        fprintf('t = %7.2f | E_D = %.10f  E_S64 = %.10f  rel||uS-uD|| = %.2e | %.1f min\n', ...
            n*dt, E_D(iR), E_S64(iR), dU(iR), toc/60);
    end
end
wait(g);
fprintf('Done: %.1f min\n', toc/60);

UD = gather(U_D); US = double(gather(U_S));
fprintf('Energy decreasing: double %d, single (fp64 energy) %d\n', all(diff(E_D) <= 0), all(diff(E_S64) <= 0));
fprintf('At Tf: rel||uS-uD|| = %.3e, max|uS-uD| = %.3e\n', dU(end), max(abs(US(:) - UD(:))));
tag = sprintf('IC%s_N%d_T%g', IC, N, Tf);
save(sprintf('BCP_CS_SvD_%s.mat', tag), 't_ax', 'E_D', 'E_S32', 'E_S64', ...
     'mErr_D', 'mErr_S', 'dU', 'N', 'L', 'dt', 'nE', 'alpha', 'epsilon', 'ubar_offset', 'a_split', 'IC');

%% Figure 1: isosurfaces at Tf
x = linspace(0, L, N);
figure(1); clf; set(gcf, 'Color', 'w', 'Position', [50 50 1800 600]);
titles = {'Double precision', 'Single precision'};
fields = {UD, US};
for p = 1:2
    subplot(1,3,p);
    q1 = patch(isosurface(x, x, x, fields{p},  isoLev)); set(q1, 'FaceColor', [0.85 0.1 0.1], 'EdgeColor', 'none');
    q2 = patch(isosurface(x, x, x, fields{p}, -isoLev)); set(q2, 'FaceColor', [0.1 0.25 0.85], 'EdgeColor', 'none');
    camlight; lighting phong; axis([0 L 0 L 0 L]); view(3);
    set(gca, 'FontSize', 13);
    title(sprintf('%s, N = %d^3, T = %g', titles{p}, N, Tf));
end
subplot(1,3,3);
dF = abs(US - UD);
slice(x, x, x, dF, L/2, L/2, L/2); shading interp; colorbar;
axis([0 L 0 L 0 L]); view(3); box on;
set(gca, 'FontSize', 13);
title(sprintf('|u_S - u_D|: max = %.1e', max(dF(:))));

%% Figure 2: energy
figure(2); clf; set(gcf, 'Color', 'w');
semilogx(t_ax(2:end), E_D(2:end),   'k-',  'LineWidth', 2.5); hold on;
semilogx(t_ax(2:end), E_S32(2:end), 'r--', 'LineWidth', 2);
semilogx(t_ax(2:end), E_S64(2:end), 'b:',  'LineWidth', 2.5);
grid on; set(gca, 'FontSize', 13);
xlabel('Time $t$', 'Interpreter', 'latex', 'FontSize', 15);
ylabel('Energy $\mathcal{E}(u)$', 'Interpreter', 'latex', 'FontSize', 15);
legend('Double', 'Single (energy in fp32)', 'Single (energy in fp64)', 'Location', 'NorthEast');
title('Energy: single vs double precision', 'FontSize', 15);

%% Figure 3: relative energy rate, as in EwC (Eq. 48), with the fp32 floor
Tr = t_ax(2:end); Dt_rec = nE*dt;
rate_D   = abs(diff(E_D))   ./ (Dt_rec*abs(E_D(1:end-1)));
rate_S32 = abs(diff(E_S32)) ./ (Dt_rec*abs(E_S32(1:end-1)));
rate_S64 = abs(diff(E_S64)) ./ (Dt_rec*abs(E_S64(1:end-1)));
floor32  = eps('single')/Dt_rec * ones(size(Tr));
figure(3); clf; set(gcf, 'Color', 'w');
semilogy(Tr, rate_D,   'k-',  'LineWidth', 2.5); hold on;
semilogy(Tr, rate_S32, 'r--', 'LineWidth', 1.5);
semilogy(Tr, rate_S64, 'b:',  'LineWidth', 2.5);
semilogy(Tr, floor32,  'm-.', 'LineWidth', 1.5);
grid on; set(gca, 'FontSize', 13);
xlabel('Time $t$', 'Interpreter', 'latex', 'FontSize', 15);
ylabel('$|\mathcal{E}^{n+1}-\mathcal{E}^{n}|/(\Delta t\,|\mathcal{E}^{n}|)$', 'Interpreter', 'latex', 'FontSize', 15);
legend('Double', 'Single (energy in fp32)', 'Single (energy in fp64)', ...
       '$\epsilon_{32}/\Delta t_{rec}$', 'Interpreter', 'latex', 'Location', 'NorthEast');
title('Relative energy rate', 'FontSize', 15);

%% Figure 4: relative difference between the single and double fields
figure(4); clf; set(gcf, 'Color', 'w');
semilogy(t_ax, dU, 'b-', 'LineWidth', 2.5); grid on; set(gca, 'FontSize', 13);
xlabel('Time $t$', 'Interpreter', 'latex', 'FontSize', 15);
ylabel('$\|u_S - u_D\|_{L^2}/\|u_D\|_{L^2}$', 'Interpreter', 'latex', 'FontSize', 15);
title('Single vs double: field difference', 'FontSize', 15);

%% Figure 5: mass error, drift of the mean
figure(5); clf; set(gcf, 'Color', 'w');
semilogy(t_ax, max(mErr_D, 1e-20), 'k-', 'LineWidth', 2.5); hold on;
semilogy(t_ax, max(mErr_S, 1e-20), 'r-', 'LineWidth', 2.5);
grid on; set(gca, 'FontSize', 13);
xlabel('Time $t$', 'Interpreter', 'latex', 'FontSize', 15);
ylabel('$|M(t) - M(0)|/|\Omega|$', 'Interpreter', 'latex', 'FontSize', 15);
legend('Double', 'Single', 'Location', 'SouthEast');
title('Mass error (drift of the mean)', 'FontSize', 15);

%% Figure 6: radially averaged structure factor S(k) at Tf
[kr, S_D] = structureFactor(UD, N);
[~,  S_S] = structureFactor(US, N);
figure(6); clf; set(gcf, 'Color', 'w');
loglog(kr, S_D, 'k-', 'LineWidth', 2.5); hold on;
loglog(kr, S_S, 'r--', 'LineWidth', 2);
grid on; set(gca, 'FontSize', 13);
xlabel('$|k|$', 'Interpreter', 'latex', 'FontSize', 15);
ylabel('$S(k, T_f)$', 'Interpreter', 'latex', 'FontSize', 15);
legend('Double', 'Single', 'Location', 'SouthWest');
title(sprintf('Structure factor at T = %g', Tf), 'FontSize', 15);

%% ================= Local functions =================
function [inv_cs, hat_a] = buildOps(k2, dt, eps2, a, alpha, ubar, N)
    inv_cs = 1 ./ (1 + dt*(eps2*k2.^2 + a*k2 + alpha));
    hat_a = zeros(N, N, N, 'gpuArray');
    hat_a(1,1,1) = alpha*ubar*N^3*dt;                % zero-mode forcing alpha*ubar
end

function [U, hatU] = csStep(U, hatU, op, dt, a)
    % one CS step for BCP (works in single or double, depending on the inputs)
    hatU = (hatU - dt*op.k2.*fftn(2*(U.^3 - U) - a*U) + op.hat_a) .* op.inv_cs;
    U    = real(ifftn(hatU));
end

function En = bcpEnergy(U, hatU, k2, eps2, alpha, h, N)
    % E = int( (u^2-1)^2/2 + eps^2/2 |grad u|^2 ) + alpha/2 int |grad psi|^2,
    % evaluated in the precision of the inputs
    P = abs(hatU).^2; P(1,1,1) = 0;
    Egrad = 0.5*eps2*sum(P.*k2, 'all');
    k2(1,1,1) = 1;
    Enl   = 0.5*alpha*sum(P./k2, 'all');
    Ewell = 0.5*sum((U.^2 - 1).^2, 'all');
    En = double(gather(h^3*(Ewell + (Egrad + Enl)/N^3)));
end

function [ED, ES32, ES64, mD, mS, dU] = diagnostics(UD, hatUD, US, hatUS, k2D, eps2, alpha, h, N, Mass0, Vol)
    ED   = bcpEnergy(UD, hatUD, k2D, eps2, alpha, h, N);                         % double run
    ES32 = bcpEnergy(US, hatUS, single(k2D), single(eps2), single(alpha), single(h), N);  % single run, fp32 energy
    USd  = double(US);
    ES64 = bcpEnergy(USd, fftn(USd), k2D, eps2, alpha, h, N);                     % single run, fp64 energy
    mD = abs(gather(sum(UD(:)))*h^3 - Mass0)/Vol;                                % drift of the mean
    mS = abs(gather(sum(USd(:)))*h^3 - Mass0)/Vol;                               % mass summed in double
    dU = gather(sqrt(sum((USd - UD).^2, 'all')/sum(UD.^2, 'all')));              % relative L2 difference
end

function [kr, Sk] = structureFactor(U, N)
    % radially averaged structure factor |u_hat(k)|^2 (mean removed)
    Uh = fftn(gpuArray(U - mean(U(:))));
    P = gather(abs(Uh).^2) / N^3;
    k = [0:N/2, -N/2+1:-1];
    [Kx, Ky, Kz] = meshgrid(k, k, k);
    Kmag = round(sqrt(Kx.^2 + Ky.^2 + Kz.^2));
    kmax = N/2;
    Sk = accumarray(Kmag(:) + 1, P(:)) ./ accumarray(Kmag(:) + 1, 1);
    kr = (0:numel(Sk)-1)';
    keep = kr >= 1 & kr <= kmax;
    kr = kr(keep); Sk = Sk(keep);
end

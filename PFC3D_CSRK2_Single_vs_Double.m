%% PFC3D_CSRK2_Single_vs_Double.m
% NEW: PFC + anisotropy with CSRK2, single vs double side by side, on the RTX PRO.
% Same CSRK2 stages as PFC3D_CSRK2_bench.m; same figures as BCP_CS_Single_vs_Double.m.
%
%   phi_t = Lap( (1-r) phi + 2 Lap phi + Lap^2 phi + phi^3 - beta phi_ee ),
%   e = (cos theta, sin theta, 0)
%
% Energy  E = int (1-r)/2 phi^2 - |grad phi|^2 + 1/2 (Lap phi)^2 + 1/4 phi^4
%             + beta/2 (e . grad phi)^2
%
% Two runs advanced side by side:  (D) double,  (S) single (field, FFTs and symbols in fp32).
% Same IC as the bench code (gpurng(1)), so the double run at t = 10 must give the bench
% fingerprint L2 = 5.469569695809 (256^3): printed as a check.
%
% Prints: s/step D and S (scheme only, diagnostics excluded), D/S, rel ||uS-uD||, max |uS-uD|,
%         energies, drift of the mean, energy monotone.
% Figures (saved as PNG): 1 trio, 2 energy, 3 relative energy rate, 4 rel diff, 5 mass, 6 S(k).

clear; clc;

%% ---- PARAMETERS -----------------------------------------
N        = 256;         % 512 also fine on the RTX PRO (about 6x longer)
Tf       = 100;         % final time (10^4 steps)
dt       = 0.01;
a_split  = 2;           % stabilization a
r        = 0.5;         % undercooling
beta     = 0.1;         % field strength
theta    = 45;          % field angle in x-y plane, degrees
ubar     = 0;           % mean density
nE       = 10;          % diagnostics every nE steps
isoLev   = 0.4;         % isosurfaces phi = +isoLev (red), -isoLev (blue); lower it if empty
plotStride = 2;         % 256^3 -> 128^3 for the isosurfaces

%% ---- DOMAIN ---------------------------------------------
q0    = sqrt(3)/2;
M_dom = 2*10/q0;
L     = M_dom*pi;
h     = L/N;
Vol   = L^3;

%% ---- GPU, SYMBOLS (double) ------------------------------
g = gpuDevice(1);
fprintf('Using GPU: %s (Available: %.1f GB)\n', g.Name, g.AvailableMemory/1e9);
k1d = gpuArray([0:N/2, -N/2+1:-1] / (M_dom/2));
K2  = reshape(k1d.^2, N, 1, 1) + reshape(k1d.^2, 1, N, 1) + reshape(k1d.^2, 1, 1, N);
th  = theta*pi/180;
KX  = (reshape(k1d, 1, N, 1)*cos(th) + reshape(k1d, N, 1, 1)*sin(th)).^2;   % N x N, x-y plane only
clear k1d

opD.K2 = K2;          opD.KX = KX;          opD.c = 2/3*dt;
opD.A  = 1 - r + a_split;                   opD.beta = beta;   opD.a = a_split;

%% ---- SINGLE: same operators cast to fp32 ----------------
opS.K2 = single(K2);  opS.KX = single(KX);  opS.c = single(opD.c);
opS.A  = single(opD.A);                     opS.beta = single(beta); opS.a = single(a_split);

%% ---- INITIAL CONDITION (as in the bench code) ------------
gpurng(1);
U_D = .01*rand(N,N,N,'gpuArray') + ubar;
U_S = single(U_D);
hatU_D = fftn(U_D);
hatU_S = fftn(U_S);
Mass0  = h^3*gather(sum(U_D(:)));

%% ---- STORAGE --------------------------------------------
nSteps = round(Tf/dt);
nRec   = floor(nSteps/nE) + 1;
t_ax = zeros(nRec,1); E_D = t_ax; E_S32 = t_ax; E_S64 = t_ax;
mErr_D = t_ax; mErr_S = t_ax; dU = t_ax;
iR = 1;
[E_D(1), E_S32(1), E_S64(1), mErr_D(1), mErr_S(1), dU(1)] = ...
    diagnostics(U_D, hatU_D, U_S, hatU_S, opD, opS, r, h, N, Mass0, Vol);

%% ---- WARM-UP (not timed, on copies) ---------------------
[~, ~] = csrk2Step(U_D, hatU_D, opD);
[~, ~] = csrk2Step(U_S, hatU_S, opS);
wait(g);

%% ---- TIME STEPPING (both runs side by side) --------------
fprintf('PFC CSRK2, single vs double, N = %d^3, dt = %g, %d steps, r = %g, beta = %g, theta = %g\n', ...
        N, dt, nSteps, r, beta, theta);
tD = 0; tS = 0; tic;
for n = 1:nSteps
    t0 = tic; [U_D, hatU_D] = csrk2Step(U_D, hatU_D, opD); wait(g); tD = tD + toc(t0);
    t0 = tic; [U_S, hatU_S] = csrk2Step(U_S, hatU_S, opS); wait(g); tS = tS + toc(t0);

    if mod(n, nE) == 0
        iR = iR + 1; t_ax(iR) = n*dt;
        [E_D(iR), E_S32(iR), E_S64(iR), mErr_D(iR), mErr_S(iR), dU(iR)] = ...
            diagnostics(U_D, hatU_D, U_S, hatU_S, opD, opS, r, h, N, Mass0, Vol);
    end
    if n == round(10/dt)          % check against the bench run (t = 10)
        fprintf('Check t = 10: double L2 = %.12e  (bench 256^3: 5.469569695809e+00)\n', ...
                gather(norm(U_D(:)))*h^1.5);
    end
    if mod(n, round(nSteps/20)) == 0
        fprintf('t = %7.2f | E_D = %.10e  E_S64 = %.10e  rel||uS-uD|| = %.2e | %.1f min\n', ...
            n*dt, E_D(iR), E_S64(iR), dU(iR), toc/60);
    end
end
wait(g);
fprintf('Done: %.1f min\n', toc/60);

%% ---- SUMMARY ---------------------------------------------
UD = gather(U_D); US = double(gather(U_S));
fprintf('\n================= PFC SINGLE vs DOUBLE =================\n');
fprintf('GPU               : %s\n', g.Name);
fprintf('Time per step     : double %.4f s, single %.4f s, D/S = %.2f  (scheme only)\n', ...
        tD/nSteps, tS/nSteps, tD/tS);
fprintf('Energy decreasing : double %d, single (fp64 energy) %d\n', all(diff(E_D) <= 0), all(diff(E_S64) <= 0));
fprintf('Energy final      : double %.10e, single (fp64) %.10e\n', E_D(end), E_S64(end));
fprintf('At Tf             : rel||uS-uD|| = %.3e, max|uS-uD| = %.3e, max|uD| = %.3f\n', ...
        dU(end), max(abs(US(:) - UD(:))), max(abs(UD(:))));
fprintf('Drift of the mean : double %.2e, single %.2e (max over the run)\n', max(mErr_D), max(mErr_S));
fprintf('=========================================================\n');

tag = sprintf('N%d_T%g', N, Tf);
save(sprintf('PFC_CSRK2_SvD_%s.mat', tag), 't_ax', 'E_D', 'E_S32', 'E_S64', ...
     'mErr_D', 'mErr_S', 'dU', 'N', 'L', 'dt', 'nE', 'r', 'beta', 'theta', 'a_split', 'tD', 'tS');

%% Figure 1: isosurfaces at Tf (red +isoLev, blue -isoLev) + slices of |uS - uD|
idx = 1:plotStride:N;
x = linspace(0, L, N); xp = x(idx);
figure(1); clf; set(gcf, 'Color', 'w', 'Position', [50 50 1800 600]);
titles = {'Double precision', 'Single precision'};
fields = {UD(idx,idx,idx), US(idx,idx,idx)};
for p = 1:2
    subplot(1,3,p);
    q1 = patch(isosurface(xp, xp, xp, fields{p},  isoLev)); set(q1, 'FaceColor', [0.85 0.1 0.1], 'EdgeColor', 'none');
    q2 = patch(isosurface(xp, xp, xp, fields{p}, -isoLev)); set(q2, 'FaceColor', [0.1 0.25 0.85], 'EdgeColor', 'none');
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
saveas(gcf, 'SinglevsDouble_PFC.png');

%% Figure 2: energy
figure(2); clf; set(gcf, 'Color', 'w');
semilogx(t_ax(2:end), E_D(2:end),   'k-',  'LineWidth', 2.5); hold on;
semilogx(t_ax(2:end), E_S32(2:end), 'r--', 'LineWidth', 2);
semilogx(t_ax(2:end), E_S64(2:end), 'b:',  'LineWidth', 2.5);
grid on; set(gca, 'FontSize', 13);
xlabel('Time $t$', 'Interpreter', 'latex', 'FontSize', 15);
ylabel('Energy $\mathcal{E}(\phi)$', 'Interpreter', 'latex', 'FontSize', 15);
legend('Double', 'Single (energy in fp32)', 'Single (energy in fp64)', 'Location', 'NorthEast');
title('PFC energy: single vs double precision', 'FontSize', 15);
saveas(gcf, 'PFC_energy.png');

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
title('PFC relative energy rate', 'FontSize', 15);
saveas(gcf, 'PFC_rate.png');

%% Figure 4: relative difference between the single and double fields
figure(4); clf; set(gcf, 'Color', 'w');
semilogy(t_ax, dU, 'b-', 'LineWidth', 2.5); grid on; set(gca, 'FontSize', 13);
xlabel('Time $t$', 'Interpreter', 'latex', 'FontSize', 15);
ylabel('$\|\phi_S - \phi_D\|_{L^2}/\|\phi_D\|_{L^2}$', 'Interpreter', 'latex', 'FontSize', 15);
title('PFC single vs double: field difference', 'FontSize', 15);
saveas(gcf, 'PFC_diff.png');

%% Figure 5: mass error, drift of the mean
figure(5); clf; set(gcf, 'Color', 'w');
semilogy(t_ax, max(mErr_D, 1e-20), 'k-', 'LineWidth', 2.5); hold on;
semilogy(t_ax, max(mErr_S, 1e-20), 'r-', 'LineWidth', 2.5);
grid on; set(gca, 'FontSize', 13);
xlabel('Time $t$', 'Interpreter', 'latex', 'FontSize', 15);
ylabel('$|M(t) - M(0)|/|\Omega|$', 'Interpreter', 'latex', 'FontSize', 15);
legend('Double', 'Single', 'Location', 'SouthEast');
title('PFC mass error (drift of the mean)', 'FontSize', 15);
saveas(gcf, 'PFC_mass.png');

%% Figure 6: radially averaged structure factor S(k) at Tf (physical |k|)
[kr, S_D] = structureFactor(UD, N, M_dom);
[~,  S_S] = structureFactor(US, N, M_dom);
figure(6); clf; set(gcf, 'Color', 'w');
loglog(kr, S_D, 'k-', 'LineWidth', 2.5); hold on;
loglog(kr, S_S, 'r--', 'LineWidth', 2);
grid on; set(gca, 'FontSize', 13);
xlabel('$|k|$', 'Interpreter', 'latex', 'FontSize', 15);
ylabel('$S(k, T_f)$', 'Interpreter', 'latex', 'FontSize', 15);
legend('Double', 'Single', 'Location', 'SouthWest');
title(sprintf('PFC structure factor at T = %g', Tf), 'FontSize', 15);
saveas(gcf, 'PFC_Sk.png');

%% ================= Local functions =================
function [U, hatU] = csrk2Step(U, hatU, op)
% one CSRK2 step (three stages); single or double, depending on the inputs
    F = fftn(U.*(U.^2 - op.a));
    Q = arrayfun(@stage1, hatU, F, op.K2, op.KX, op.c, op.A, op.beta);
    U = real(ifftn(Q));
    F = fftn(U.*(U.^2 - op.a));
    S = arrayfun(@partS, hatU, Q, F, op.K2, op.c);
    Q = arrayfun(@stage2, S, hatU, Q, op.K2, op.KX, op.c, op.A, op.beta);
    U = real(ifftn(Q));
    F = fftn(U.*(U.^2 - op.a));
    hatU = arrayfun(@stage3, S, Q, F, op.K2, op.KX, op.c, op.A, op.beta);
    U = real(ifftn(hatU));
end

function out = stage1(P, f, k2, kx2, c, A, beta)
    D   = 1 + c*k2*(A + k2*k2 + beta*kx2);
    out = (P + c*(-k2*f + 2*k2*k2*P)) / D;
end

function out = partS(P, Q, f, k2, c)
    out = 1.5*P - 0.5*Q + c*(-k2*f + 2*k2*k2*Q);
end

function out = stage2(S, P, Q, k2, kx2, c, A, beta)
    D   = 1 + c*k2*(A + k2*k2 + beta*kx2);
    out = (S + 0.375*(P - Q)) / D;
end

function out = stage3(S, Q, f, k2, kx2, c, A, beta)
    D   = 1 + c*k2*(A + k2*k2 + beta*kx2);
    out = (S + (1 - D)*Q + c*(-k2*f + 2*k2*k2*Q)) / D;
end

function E = energyPFC(U, hatU, K2, KX, r, beta, h, N)
% quadratic part by Parseval, quartic part in real space; in the precision of the inputs
    Eq = arrayfun(@esym, K2, KX, hatU, r, beta);
    E  = double(gather(h^3*(sum(Eq(:))/N^3 + 0.25*sum(U(:).^4))));
end

function out = esym(k2, kx2, hu, r, beta)
    out = ((1-r)/2 - k2 + 0.5*k2*k2 + 0.5*beta*kx2) * (real(hu)^2 + imag(hu)^2);
end

function [ED, ES32, ES64, mD, mS, dU] = diagnostics(UD, hatUD, US, hatUS, opD, opS, r, h, N, Mass0, Vol)
    ED   = energyPFC(UD, hatUD, opD.K2, opD.KX, r, opD.beta, h, N);                     % double run
    ES32 = energyPFC(US, hatUS, opS.K2, opS.KX, single(r), opS.beta, single(h), N);     % single run, fp32 energy
    USd  = double(US);
    ES64 = energyPFC(USd, fftn(USd), opD.K2, opD.KX, r, opD.beta, h, N);               % single run, fp64 energy
    mD = abs(gather(sum(UD(:)))*h^3 - Mass0)/Vol;                                      % drift of the mean
    mS = abs(gather(sum(USd(:)))*h^3 - Mass0)/Vol;                                     % mass summed in double
    dU = gather(sqrt(sum((USd - UD).^2, 'all')/sum(UD.^2, 'all')));                    % relative L2 difference
end

function [kr, Sk] = structureFactor(U, N, M_dom)
% radially averaged structure factor |u_hat(k)|^2 (mean removed), physical |k|
    Uh = fftn(gpuArray(U - mean(U(:))));
    P = gather(abs(Uh).^2) / N^3;
    k = [0:N/2, -N/2+1:-1];
    [Kx, Ky, Kz] = meshgrid(k, k, k);
    Kmag = round(sqrt(Kx.^2 + Ky.^2 + Kz.^2));
    clear Kx Ky Kz
    Sk = accumarray(Kmag(:) + 1, P(:)) ./ accumarray(Kmag(:) + 1, 1);
    kr = (0:numel(Sk)-1)';
    keep = kr >= 1 & kr <= N/2;
    kr = kr(keep)/(M_dom/2); Sk = Sk(keep);
end

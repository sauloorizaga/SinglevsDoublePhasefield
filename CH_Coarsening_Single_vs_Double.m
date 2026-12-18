%% CH_Coarsening_Single_vs_Double.m
% NEW: Cahn--Hilliard coarsening, single vs double, set up as in the CiCP coarsening study
% (Dai & Du, JCP 310 (2016) 85-108: exponent = slope of log(Ebar) vs log(t), Ebar = E/|Omega| ~ t^(-1/3)).
% Based on BCP_Single_vs_Double_256.m (same RCS step, same diagnostics, same figure style).
%
% Model (as in CiCP):  u_t = Lap( u^3 - u - eps^2 Lap u ),   F(u) = (u^2-1)^2/4
% Scheme: RCS (coarse CS step dt, two fine CS steps dt/2, U = 2*Uf - Uc), a = 1
% Initial data (as in CiCP): random perturbation of amplitude 0.01 generated with a fixed seed
%   on a 64^3 grid and spectrally interpolated to N^3, so every N starts from the same smooth function.
%
% Two runs advanced side by side:  (D) double,  (S) single (field, FFTs and operators in fp32).
% Coarsening exponent, for each precision, on [fitWin(1), fitWin(2)]:
%   (1) energy (CiCP):  slope of log(Ebar) vs log(t)         -> about -1/3
%   (2) length:         slope of log(L)    vs log(t), L = 2*pi/k1 -> about +1/3
%
% Settings:
%   quick test : N = 128, Lbox = 5*pi,  fitWin = [5 25]    (eps/h = 0.81, about 2 min)
%   CiCP row   : N = 256, Lbox = 10*pi, fitWin = [25 100]  (eps/h = 0.81; CiCP Table 1: -0.3121)

clear; clc;

%% Parameters
scheme      = 'CS';     % NEW: 'CS' (CiCP code, first order) or 'RCS' (second order)
N           = 512;      % grid points per dimension (quick test 128; CiCP rows 256 and 512)   % NEW: 512
Lbox        = 16*pi;    % domain [0,Lbox]^3 (quick test 5*pi; 10*pi with 256; 16*pi with 512)   % NEW: 16*pi
Tf          = 100;      % final time
dt          = 0.01;     % time step
epsilon     = 0.1;      % interface parameter (CiCP)
ubar_offset = 0;        % mean composition (symmetric quench)
a_split     = 1;        % convex splitting parameter (CiCP)
nE          = 10;       % record diagnostics every nE steps
fitWin      = [50 100]; % fitting window (quick test [5 25]; [25 100] with 256; [50 100] with 512, CiCP -0.3198)   % NEW
M0grid      = 64;       % grid of the random initial data (CiCP)

%% Setup (double)
g = gpuDevice;
eps2 = epsilon^2; L = Lbox; h = L/N; Vol = L^3;
k = gpuArray((2*pi/L)*[0:N/2, -N/2+1:-1]);              % wavenumbers scaled with the box
[Kx, Ky, Kz] = meshgrid(k, k, k);
k2_D = Kx.^2 + Ky.^2 + Kz.^2;
clear Kx Ky Kz;

rng(151);                                               % NEW: same seed as the CiCP code
U64 = 0.01*rand(M0grid, M0grid, M0grid) + ubar_offset;  % random data on 64^3 (CiCP)
U_D = gpuArray(specInterp(U64, N));                     % same smooth function on every N
Mass0 = gather(sum(U_D(:)))*h^3;
fprintf('eps/h = %.2f\n', epsilon/h);

[opD.inv_cs, opD.inv_f] = buildOps(k2_D, dt, eps2, a_split);
opD.k2 = k2_D;

%% Setup (single): same IC and operators cast to fp32
U_S = single(U_D);
opS.k2     = single(k2_D);
opS.inv_cs = single(opD.inv_cs);
opS.inv_f  = single(opD.inv_f);

hatU_D = fftn(U_D); Uold_D = U_D;
hatU_S = fftn(U_S); Uold_S = U_S;

%% Diagnostics storage
nSteps = round(Tf/dt);
nRec = floor(nSteps/nE) + 1;
t_ax = zeros(nRec,1); E_D = t_ax; E_S32 = t_ax; E_S64 = t_ax;
mErr_D = t_ax; mErr_S = t_ax; dU = t_ax; L_D = t_ax; L_S = t_ax;
iR = 1;
[E_D(1), E_S32(1), E_S64(1), mErr_D(1), mErr_S(1), dU(1), L_D(1), L_S(1)] = ...
    diagnostics(U_D, hatU_D, U_S, hatU_S, opD.k2, eps2, h, N, Mass0, Vol);

%% Time stepping (both runs side by side)
fprintf('CH coarsening (%s), single vs double, N = %d^3, L = %.2f, %d steps\n', scheme, N, L, nSteps);
tic;
for n = 1:nSteps
    if strcmp(scheme, 'CS')                                                    % NEW: CiCP CS step
        [U_D, hatU_D] = csStep(U_D, hatU_D, opD, dt, a_split);
        [U_S, hatU_S] = csStep(U_S, hatU_S, opS, dt, a_split);
    else
        [U_D, Uold_D, hatU_D] = rcsStep(U_D, Uold_D, hatU_D, opD, dt, a_split);
        [U_S, Uold_S, hatU_S] = rcsStep(U_S, Uold_S, hatU_S, opS, dt, a_split);
    end

    if mod(n, nE) == 0
        iR = iR + 1; t_ax(iR) = n*dt;
        [E_D(iR), E_S32(iR), E_S64(iR), mErr_D(iR), mErr_S(iR), dU(iR), L_D(iR), L_S(iR)] = ...
            diagnostics(U_D, hatU_D, U_S, hatU_S, opD.k2, eps2, h, N, Mass0, Vol);
    end
    if mod(n, 500) == 0
        wait(g);
        fprintf('t = %6.2f | E_D = %.8f  E_S64 = %.8f  rel||uS-uD|| = %.2e | L_D = %.4f  L_S = %.4f | %.1f min\n', ...
            n*dt, E_D(iR), E_S64(iR), dU(iR), L_D(iR), L_S(iR), toc/60);
    end
end
wait(g);
fprintf('Done: %.1f min\n', toc/60);

%% Coarsening exponents on fitWin
w  = t_ax >= fitWin(1) & t_ax <= fitWin(2);
qD = polyfit(log(t_ax(w)), log(E_D(w)/Vol),   1);      % energy, as in CiCP
qS = polyfit(log(t_ax(w)), log(E_S64(w)/Vol), 1);
pD = polyfit(log(t_ax(w)), log(L_D(w)), 1);            % length
pS = polyfit(log(t_ax(w)), log(L_S(w)), 1);
fprintf('\nCoarsening exponent on [%g, %g]   (Lifshitz-Slyozov: -1/3 and +1/3)\n', fitWin(1), fitWin(2));
fprintf('  energy  Ebar ~ t^p : double = %.4f, single = %.4f\n', qD(1), qS(1));
fprintf('  length  L    ~ t^p : double = %.4f, single = %.4f\n', pD(1), pS(1));

UD = gather(U_D); US = double(gather(U_S));
tag = sprintf('%s_N%d_L%gpi', scheme, N, round(L/pi));                    % NEW: scheme in the file name
save(sprintf('CH_coarsening_SvD_%s.mat', tag), 't_ax', 'E_D', 'E_S32', 'E_S64', ...
     'mErr_D', 'mErr_S', 'dU', 'L_D', 'L_S', 'qD', 'qS', 'pD', 'pS', 'fitWin', ...
     'N', 'L', 'dt', 'nE', 'epsilon', 'ubar_offset', 'a_split');

%% Figure 1: interface u = 0 at Tf
x = linspace(0, L, N);
figure(1); clf; set(gcf, 'Color', 'w', 'Position', [50 50 1800 600]);
titles = {'Double precision', 'Single precision'};
fields = {UD, US};
for p = 1:2
    subplot(1,3,p);
    q1 = patch(isosurface(x, x, x, fields{p},  0.15)); set(q1, 'FaceColor', [0.85 0.1 0.1], 'EdgeColor', 'none');  % NEW: u = +0.15, red
    q2 = patch(isosurface(x, x, x, fields{p}, -0.15)); set(q2, 'FaceColor', [0.1 0.25 0.85], 'EdgeColor', 'none'); % NEW: u = -0.15, blue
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

%% Figure 2: energy density with the t^(-1/3) reference (as in CiCP)
figure(2); clf; set(gcf, 'Color', 'w');
loglog(t_ax(2:end), E_D(2:end)/Vol,   'k-',  'LineWidth', 2.5); hold on;
loglog(t_ax(2:end), E_S32(2:end)/Vol, 'r--', 'LineWidth', 2);
loglog(t_ax(2:end), E_S64(2:end)/Vol, 'b:',  'LineWidth', 2.5);
tref = t_ax(w); e0 = E_D(find(w,1))/Vol;
loglog(tref, 1.15*e0*(tref/tref(1)).^(-1/3), 'm-.', 'LineWidth', 1.5);
xline(fitWin(1), ':', 'Color', [0.5 0.5 0.5]); xline(fitWin(2), ':', 'Color', [0.5 0.5 0.5]);
grid on; set(gca, 'FontSize', 13);
xlabel('Time $t$', 'Interpreter', 'latex', 'FontSize', 15);
ylabel('$\bar{\mathcal{E}} = \mathcal{E}/|\Omega|$', 'Interpreter', 'latex', 'FontSize', 15);
legend(sprintf('Double (slope %.4f)', qD(1)), 'Single (energy in fp32)', ...
       sprintf('Single, fp64 energy (slope %.4f)', qS(1)), '$t^{-1/3}$', ...
       'Interpreter', 'latex', 'Location', 'SouthWest');
title('Energy density: single vs double precision', 'FontSize', 15);

%% Figure 3: relative energy rate, as in EwC (Eq. 48): delta_E = |E^{n+1} - E^n| / (dt |E^n|)   % NEW
Tr = t_ax(2:end); Dt_rec = nE*dt;
rate_D   = abs(diff(E_D))   ./ (Dt_rec*abs(E_D(1:end-1)));     % NEW: relative rate, as in EwC
rate_S32 = abs(diff(E_S32)) ./ (Dt_rec*abs(E_S32(1:end-1)));
rate_S64 = abs(diff(E_S64)) ./ (Dt_rec*abs(E_S64(1:end-1)));
floor32  = eps('single')/Dt_rec * ones(size(Tr));             % NEW: fp32 floor, a constant in relative form
figure(3); clf; set(gcf, 'Color', 'w');
semilogy(Tr, rate_D,   'k-',  'LineWidth', 2.5); hold on;     % NEW: linear time, log rate (EwC style)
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

%% Figure 5: mass error, as drift of the mean (the mean is close to 0 here)
figure(5); clf; set(gcf, 'Color', 'w');
semilogy(t_ax, max(mErr_D, 1e-20), 'k-', 'LineWidth', 2.5); hold on;
semilogy(t_ax, max(mErr_S, 1e-20), 'r-', 'LineWidth', 2.5);
grid on; set(gca, 'FontSize', 13);
xlabel('Time $t$', 'Interpreter', 'latex', 'FontSize', 15);
ylabel('$|M(t) - M(0)|/|\Omega|$', 'Interpreter', 'latex', 'FontSize', 15);
legend('Double', 'Single', 'Location', 'SouthEast');
title('Mass error (drift of the mean)', 'FontSize', 15);

%% Figure 6: radially averaged structure factor S(k) at Tf
[kr, S_D] = structureFactor(UD, N, L);
[~,  S_S] = structureFactor(US, N, L);
figure(6); clf; set(gcf, 'Color', 'w');
loglog(kr, S_D, 'k-', 'LineWidth', 2.5); hold on;
loglog(kr, S_S, 'r--', 'LineWidth', 2);
grid on; set(gca, 'FontSize', 13);
xlabel('$|k|$', 'Interpreter', 'latex', 'FontSize', 15);
ylabel('$S(k, T_f)$', 'Interpreter', 'latex', 'FontSize', 15);
legend('Double', 'Single', 'Location', 'SouthWest');
title(sprintf('Structure factor at T = %g', Tf), 'FontSize', 15);

%% Figure 7: characteristic length L(t), with the t^(1/3) reference
figure(7); clf; set(gcf, 'Color', 'w');
loglog(t_ax(2:end), L_D(2:end), 'k-',  'LineWidth', 2.5); hold on;
loglog(t_ax(2:end), L_S(2:end), 'r--', 'LineWidth', 2);
loglog(tref, 0.85*L_D(find(w,1))*(tref/tref(1)).^(1/3), 'm-.', 'LineWidth', 1.5);
xline(fitWin(1), ':', 'Color', [0.5 0.5 0.5]); xline(fitWin(2), ':', 'Color', [0.5 0.5 0.5]);
grid on; set(gca, 'FontSize', 13);
xlabel('Time $t$', 'Interpreter', 'latex', 'FontSize', 15);
ylabel('$L(t) = 2\pi/k_1(t)$', 'Interpreter', 'latex', 'FontSize', 15);
legend(sprintf('Double (slope %.4f)', pD(1)), sprintf('Single (slope %.4f)', pS(1)), ...
       '$t^{1/3}$', 'Interpreter', 'latex', 'Location', 'NorthWest');
title('Characteristic length', 'FontSize', 15);

%% ================= Local functions =================
function u = specInterp(u0, N)
    % spectral interpolation of a periodic M^3 field to N^3 (zero padding of the spectrum)
    M = size(u0, 1);
    H = fftn(u0);
    id = [1:M/2, N-M/2+1:N];                  % modes 0..M/2-1 and -M/2..-1
    Hn = zeros(N, N, N);
    Hn(id, id, id) = H;
    u = real(ifftn(Hn)) * (N/M)^3;
end

function [inv_cs, inv_f] = buildOps(k2, dt, eps2, a)
    inv_cs = 1 ./ (1 + dt    *(eps2*k2.^2 + a*k2));
    inv_f  = 1 ./ (1 + (dt/2)*(eps2*k2.^2 + a*k2));
end

function [U, hatU] = csStep(U, hatU, op, dt, a)
    % NEW: one CS step, exactly as in the CiCP code (A1 = inv_cs, A2 = dt*k2.*inv_cs):
    %   hat_U = A1.*hat_U - A2.*fftn(U.*(U.^2 - (1+a)))
    hatU = (hatU - dt*op.k2.*fftn(U.*(U.^2 - (1 + a)))) .* op.inv_cs;
    U    = real(ifftn(hatU));
end

function [U, U_old, hatU] = rcsStep(U, U_old, hatU, op, dt, a)
    % one RCS step for CH with F'(u) = u^3 - u (works in single or double, depending on the inputs)
    Ue = 2*U - U_old;
    Uc = Ue;
    for i = 1:2
        Uc = real(ifftn((hatU + dt*(-op.k2.*fftn((Uc.^3 - Uc) - a*Uc))) .* op.inv_cs));
    end
    Uh = Ue;
    for i = 1:2
        Uh = real(ifftn((hatU + (dt/2)*(-op.k2.*fftn((Uh.^3 - Uh) - a*Uh))) .* op.inv_f));
    end
    Uf = Uh; hatUh = fftn(Uh);
    for i = 1:2
        Uf = real(ifftn((hatUh + (dt/2)*(-op.k2.*fftn((Uf.^3 - Uf) - a*Uf))) .* op.inv_f));
    end
    U_old = U;
    U = 2*Uf - Uc;
    hatU = fftn(U);
end

function En = chEnergy(U, hatU, k2, eps2, h, N)
    % E = int( (u^2-1)^2/4 + eps^2/2 |grad u|^2 ), evaluated in the precision of the inputs
    P = abs(hatU).^2; P(1,1,1) = 0;
    Egrad = 0.5*eps2*sum(P.*k2, 'all');
    Ewell = 0.25*sum((U.^2 - 1).^2, 'all');
    En = double(gather(h^3*(Ewell + Egrad/N^3)));
end

function [ED, ES32, ES64, mD, mS, dU, LD, LS] = diagnostics(UD, hatUD, US, hatUS, k2D, eps2, h, N, Mass0, Vol)
    ED   = chEnergy(UD, hatUD, k2D, eps2, h, N);                                  % double run
    ES32 = chEnergy(US, hatUS, single(k2D), single(eps2), single(h), N);          % single run, fp32 energy
    USd  = double(US);
    ES64 = chEnergy(USd, fftn(USd), k2D, eps2, h, N);                             % single run, fp64 energy
    mD = abs(gather(sum(UD(:)))*h^3 - Mass0)/Vol;                                 % drift of the mean
    mS = abs(gather(sum(USd(:)))*h^3 - Mass0)/Vol;                                % mass summed in double
    dU = gather(sqrt(sum((USd - UD).^2, 'all')/sum(UD.^2, 'all')));               % relative L2 difference
    LD = charLength(hatUD, k2D);
    LS = charLength(double(hatUS), k2D);
end

function Lc = charLength(hatU, k2)
    % L = 2*pi/k1, k1 = sum |k| |u_hat|^2 / sum |u_hat|^2, mean (k = 0) removed
    P = abs(hatU).^2; P(1,1,1) = 0;
    k1 = sum(sqrt(k2).*P, 'all') / sum(P, 'all');
    Lc = gather(2*pi/k1);
end

function [kr, Sk] = structureFactor(U, N, L)
    % radially averaged structure factor |u_hat(k)|^2 (mean removed), shells of width 2*pi/L
    Uh = fftn(gpuArray(U - mean(U(:))));
    P = gather(abs(Uh).^2) / N^3;
    k = [0:N/2, -N/2+1:-1];
    [Kx, Ky, Kz] = meshgrid(k, k, k);
    Kmag = round(sqrt(Kx.^2 + Ky.^2 + Kz.^2));
    kmax = N/2;
    Sk = accumarray(Kmag(:) + 1, P(:)) ./ accumarray(Kmag(:) + 1, 1);   % NEW: same shell mean, much faster than @mean at 512^3
    kr = (0:numel(Sk)-1)';
    keep = kr >= 1 & kr <= kmax;
    kr = (2*pi/L)*kr(keep); Sk = Sk(keep);
end

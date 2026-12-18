%% PFC3D_CSRK2_bench.m
% BENCHMARK version of PFC3D_CSRK2_dynamics.m  (NO plots, NO big files)
% Same CSRK2 scheme, same energy/mass monitoring.
% Solve time includes the energy/mass checks, as in the original code.
% Prints a diagnostic table at the end: GPU, MATLAB version, timing,
% energy decay, mass drift, and a "fingerprint" of the final U
% (identical across GPUs up to round-off, since gpurng(1) fixes the IC).
%
%   phi_t = Lap( (1-r) phi + 2 Lap phi + Lap^2 phi + phi^3 - beta phi_ee ),
%   e = (cos theta, sin theta, 0)
%
% Energy  E = int (1-r)/2 phi^2 - |grad phi|^2 + 1/2 (Lap phi)^2 + 1/4 phi^4
%             + beta/2 (e . grad phi)^2

clear;
clc;
tic;

%% ---- PARAMETERS -----------------------------------------
N        = 512;
tfinal   = 10;
dt       = 0.01;
scheme   = 'CSRK2';     % 'CSRK2' or 'CS1'
a_split  = 2;           % stabilization a
r        = 0.5;         % undercooling
beta     = .1;          % field strength
theta    = 45;          % field angle in x-y plane, degrees
ubar     = 0;           % mean density
eEvery   = 10;          % energy/mass check every eEvery steps (included in solve time)
saveSmall  = true;      % NEW: save a small .mat (downsampled final U + energy/mass) for later plots
smallStride = 4;        % NEW: 512^3 -> 128^3 (about 8 MB in single)

%% ---- DOMAIN ---------------------------------------------
q0    = sqrt(3)/2;
M_dom = 2*10/q0*1.0;
a     = 0;
b     = M_dom * pi;
h     = (b-a)/N;

tag = sprintf('%s_N%d_dt%g_a%g_beta%g_th%g', scheme, N, dt, a_split, beta, theta);

%% ---- GPU, WAVE NUMBERS (1D vectors, implicit expansion) --
gpu = gpuDevice(1);
fprintf('Using GPU: %s (Available: %.1f GB)\n', gpu.Name, gpu.AvailableMemory/1e9);
k1d = gpuArray([0:N/2, -N/2+1:-1] / (M_dom/2));
kx2 = reshape(k1d.^2, 1, N, 1);
ky2 = reshape(k1d.^2, N, 1, 1);
kz2 = reshape(k1d.^2, 1, 1, N);
K2  = ky2 + kx2 + kz2;
if beta == 0
    KX = 0;
elseif theta == 0
    KX = kx2;
else
    th = theta*pi/180;
    kx1 = reshape(k1d, 1, N, 1);
    ky1 = reshape(k1d, N, 1, 1);
    KX  = (kx1*cos(th) + ky1*sin(th)).^2;
    clear kx1 ky1
end
clear ky2 kz2 k1d

switch scheme
    case 'CS1',   c = dt;        nst = 1;
    case 'CSRK2', c = 2/3*dt;    nst = 3;
    otherwise, error('scheme must be CS1 or CSRK2');
end
A = 1 - r + a_split;

%% ---- INITIAL CONDITION ----------------------------------
gpurng(1);
U = .01*rand(N,N,N,'gpuArray') + ubar;
fprintf('Scheme: %s | N = %d^3 | dt = %g | a = %g | r = %g | beta = %g | theta = %g | ubar = %g\n', ...
        scheme, N, dt, a_split, r, beta, theta, ubar);

%% ---- STORAGE & INITIAL DIAGNOSTICS ----------------------
nsteps  = round(tfinal/dt);
hat_U   = fftn(U);
Mass0   = h^3 * gather(sum(U(:)));
nchk    = floor(nsteps/max(eEvery,1)) + 2;
time_vec = nan(1,nchk); Energy = nan(1,nchk); Volume = nan(1,nchk);
k = 1; time_vec(k) = 0; Volume(k) = Mass0;
if eEvery > 0
    Energy(k) = energy_PFC(U, hat_U, K2, KX, r, beta, h, N);
    fprintf('t=%-8.2f  Energy=%.10e  Mass=%.10e\n', 0, Energy(k), Mass0);
end

%% ---- WARM-UP (NEW): one step on copies, not timed, state unchanged ----
% compiles the arrayfun kernels and builds the FFT plans before the clock starts;
% also the only place where GPU memory is sampled (no per-step queries in the loop)
peakGB = warmup_step(U, hat_U, K2, KX, c, A, beta, a_split, nst, gpu);
wait(gpu);

%% ---- MAIN LOOP ------------------------------------------
wait(gpu);
tLoop = tic;
t = 0;
for it = 1:nsteps
    F = fftn(U.*(U.^2 - a_split));  clear U
    if nst == 1
        hat_U = arrayfun(@stage1, hat_U, F, K2, KX, c, A, beta);  clear F
    else
        Q = arrayfun(@stage1, hat_U, F, K2, KX, c, A, beta);  clear F
        U = real(ifftn(Q));
        F = fftn(U.*(U.^2 - a_split));  clear U
        S = arrayfun(@partS, hat_U, Q, F, K2, c);  clear F
        Q = arrayfun(@stage2, S, hat_U, Q, K2, KX, c, A, beta);  clear hat_U
        U = real(ifftn(Q));
        F = fftn(U.*(U.^2 - a_split));  clear U
        hat_U = arrayfun(@stage3, S, Q, F, K2, KX, c, A, beta);  clear S Q F
    end
    U = real(ifftn(hat_U));
    t = it*dt;

    % ---- energy / mass report ----
    if eEvery > 0 && (mod(it, eEvery) == 0 || it == nsteps)
        k = k + 1;
        time_vec(k) = t;
        Energy(k)   = energy_PFC(U, hat_U, K2, KX, r, beta, h, N);
        Volume(k)   = h^3 * gather(sum(U(:)));
        flag = '';
        if Energy(k) > Energy(k-1) + 1e-10*abs(Energy(k-1)), flag = '  <-- ENERGY INCREASED'; end
        if mod(it, 50*eEvery) == 0 || it == nsteps || ~isempty(flag)
            fprintf('t=%-8.2f  Energy=%.10e  Mass=%.10e  drift=%.2e%s\n', ...
                    t, Energy(k), Volume(k), Volume(k)-Mass0, flag);
        end
    end
end
wait(gpu);
solve_time = toc(tLoop);              % scheme + energy/mass checks (no plots)

%% ---- GATHER & CHECKS ------------------------------------
clear hat_U K2 KX kx2
U = gather(U);
MassF = h^3 * sum(U(:));
keep = ~isnan(time_vec); time_vec = time_vec(keep); Energy = Energy(keep); Volume = Volume(keep);
mono = all(diff(Energy) <= 0);

%% ---- SMALL SAVE (NEW): for plotting later on the laptop ----
if saveSmall
    Usmall = single(U(1:smallStride:end, 1:smallStride:end, 1:smallStride:end));
    save(sprintf('PFC3D_%s_bench_small.mat', tag), 'Usmall', 'smallStride', 'time_vec', 'Energy', ...
         'Volume', 'a', 'b', 'N', 'dt', 'tfinal', 'r', 'beta', 'theta', 'a_split', 'scheme');
end

%% ---- DIAGNOSTIC TABLE (NEW) -------------------------------
fprintf('\n================= BENCHMARK SUMMARY =================\n');
fprintf('GPU               : %s\n', gpu.Name);
fprintf('MATLAB            : %s\n', version);
fprintf('Scheme            : %s,  N = %d^3,  dt = %g,  steps = %d\n', scheme, N, dt, nsteps);
fprintf('Solve time        : %.2f s   (%.4f s/step), energy checked every %d steps\n', solve_time, solve_time/nsteps, eEvery);
fprintf('Peak GPU memory   : %.1f GB of %.1f GB (warm-up step)\n', peakGB, gpu.TotalMemory/1e9);
fprintf('Energy decreasing : %d   (max increase %.3e)\n', mono, max(diff(Energy)));
fprintf('Energy initial    : %.10e\n', Energy(1));
fprintf('Energy final      : %.10e\n', Energy(end));
fprintf('Mass drift        : %.3e\n', abs(MassF - Mass0));
fprintf('U fingerprint     : min=%.12e  max=%.12e\n', min(U(:)), max(U(:)));
fprintf('                    mean=%.12e  L2=%.12e\n', mean(U(:)), norm(U(:))*h^1.5);
fprintf('Total wall-clock  : %.2f s\n', toc);
fprintf('=====================================================\n');

%% ==========================================================
%% LOCAL FUNCTIONS
%% ==========================================================
function peakGB = warmup_step(U, hat_U, K2, KX, c, A, beta, a_split, nst, gpu)
% NEW: one full step on local copies (inputs are not modified outside)
    F = fftn(U.*(U.^2 - a_split));
    if nst == 1
        hat_U = arrayfun(@stage1, hat_U, F, K2, KX, c, A, beta);
    else
        Q = arrayfun(@stage1, hat_U, F, K2, KX, c, A, beta);
        U = real(ifftn(Q));
        F = fftn(U.*(U.^2 - a_split));
        S = arrayfun(@partS, hat_U, Q, F, K2, c);
        Q = arrayfun(@stage2, S, hat_U, Q, K2, KX, c, A, beta);
        U = real(ifftn(Q));
        F = fftn(U.*(U.^2 - a_split));
        hat_U = arrayfun(@stage3, S, Q, F, K2, KX, c, A, beta);
    end
    U = real(ifftn(hat_U)); %#ok<NASGU>
    wait(gpu);
    peakGB = (gpu.TotalMemory - gpu.AvailableMemory)/1e9;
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

function E = energy_PFC(U, hat_U, K2, KX, r, beta, h, N)
    Eq = arrayfun(@esym, K2, KX, hat_U, r, beta);
    E  = h^3 * gather(sum(Eq(:))/N^3 + 0.25*sum(U(:).^4));
end

function out = esym(k2, kx2, hu, r, beta)
    out = ((1-r)/2 - k2 + 0.5*k2*k2 + 0.5*beta*kx2) * (real(hu)^2 + imag(hu)^2);
end
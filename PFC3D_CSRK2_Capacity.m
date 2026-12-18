%% PFC3D_CSRK2_Capacity.m
% NEW: capacity test for the paper. PFC + anisotropy, CSRK2 (same stages as PFC3D_CSRK2_bench.m).
% For each N, try DOUBLE and SINGLE: if it does not fit, print OOM; if it fits, run nsteps
% and print s/step, peak GPU memory, mass drift and energy (initial, final).
% Peak memory is sampled after every array is created during the warm-up steps (not timed).
% 1280^3 = 2.10e9 < 2^31-1, the largest MATLAB GPU array.

clear; clc;

%% ---- PARAMETERS -----------------------------------------
Nlist    = [1024 1280];
modes    = ["double" "single"];
nsteps   = 200;         % timed steps
nwarm    = 2;           % warm-up steps (not timed, peak memory sampled here)
dt       = 0.01;
a_split  = 2;
r        = 0.5;
beta     = 0.1;
theta    = 45;
ubar     = 0;

q0    = sqrt(3)/2;
M_dom = 2*10/q0;
L     = M_dom*pi;

gpu = gpuDevice(1);
fprintf('GPU: %s  (%.1f GB total)\n', gpu.Name, gpu.TotalMemory/1e9);
fprintf('PFC CSRK2 capacity test, dt = %g, %d timed steps\n\n', dt, nsteps);
fprintf('%-6s | %-7s | %-8s | %-10s | %-10s | %-10s | %-13s | %-13s\n', ...
    'N', 'mode', 'status', 's/step', 'peak GB', 'mass drift', 'E initial', 'E final');
fprintf('%s\n', repmat('-', 1, 96));

results = [];   % [N, mode(1=D,2=S), ok, s/step, peak GB, mass drift, E0, Ef]
for N = Nlist
    for j = 1:numel(modes)
        reset(gpu); gpu = gpuDevice(1);                   % clean device for every run
        try
            [ts, pk, md, E0, Ef] = runPFC(N, modes(j), nsteps, nwarm, dt, a_split, r, beta, theta, ubar, M_dom, L, gpu);
            fprintf('%-6d | %-7s | %-8s | %-10.4f | %-10.1f | %-10.2e | %-13.6e | %-13.6e\n', ...
                N, modes(j), 'OK', ts, pk, md, E0, Ef);
            results = [results; N, j, 1, ts, pk, md, E0, Ef]; %#ok<AGROW>
        catch ME
            fprintf('%-6d | %-7s | %-8s | %s\n', N, modes(j), 'OOM', ME.message);
            results = [results; N, j, 0, NaN, NaN, NaN, NaN, NaN]; %#ok<AGROW>
        end
    end
end
reset(gpu);
gname = regexprep(gpu.Name, '[^A-Za-z0-9]+', '_');
save(sprintf('PFC3D_CSRK2_Capacity_%s.mat', gname), 'results', 'Nlist', 'nsteps', 'dt', 'gname');

%% ==========================================================
%% LOCAL FUNCTIONS
%% ==========================================================
function [tstep, peak, mdrift, E0, Ef] = runPFC(N, mode, nsteps, nwarm, dt, a_split, r, beta, theta, ubar, M_dom, L, gpu)
    memUsed = @() (gpu.TotalMemory - gpu.AvailableMemory)/1e9;
    prec = char(mode);
    h = L/N;

    k1d = gpuArray(cast([0:N/2, -N/2+1:-1] / (M_dom/2), prec));
    K2  = reshape(k1d.^2, N, 1, 1) + reshape(k1d.^2, 1, N, 1) + reshape(k1d.^2, 1, 1, N);
    th  = cast(theta*pi/180, prec);
    KX  = (reshape(k1d, 1, N, 1)*cos(th) + reshape(k1d, N, 1, 1)*sin(th)).^2;   % N x N
    clear k1d
    c  = cast(2/3*dt, prec);  A = cast(1 - r + a_split, prec);
    bt = cast(beta, prec);    as = cast(a_split, prec);

    gpurng(1);
    U = cast(0.01, prec)*rand(N, N, N, prec, 'gpuArray') + cast(ubar, prec);
    hat_U = fftn(U);
    M0 = h^3*gather(sum(double(U(:))));
    E0 = energy_PFC(U, hat_U, K2, KX, cast(r, prec), bt, h, N);
    peak = memUsed();

    for n = 1:nwarm + nsteps
        if n == nwarm + 1, wait(gpu); t0 = tic; end
        sample = (n <= nwarm);                                   % memory queries only in warm-up
        F = fftn(U.*(U.^2 - as));  clear U
        Q = arrayfun(@stage1, hat_U, F, K2, KX, c, A, bt);  clear F
        if sample, peak = max(peak, memUsed()); end
        U = real(ifftn(Q));
        F = fftn(U.*(U.^2 - as));  clear U
        S = arrayfun(@partS, hat_U, Q, F, K2, c);  clear F
        if sample, peak = max(peak, memUsed()); end
        Q = arrayfun(@stage2, S, hat_U, Q, K2, KX, c, A, bt);  clear hat_U
        U = real(ifftn(Q));
        F = fftn(U.*(U.^2 - as));  clear U
        if sample, peak = max(peak, memUsed()); end
        hat_U = arrayfun(@stage3, S, Q, F, K2, KX, c, A, bt);  clear S Q F
        U = real(ifftn(hat_U));
        if sample, peak = max(peak, memUsed()); end
    end
    wait(gpu);
    tstep = toc(t0)/nsteps;
    Ef = energy_PFC(U, hat_U, K2, KX, cast(r, prec), bt, h, N);
    mdrift = abs(h^3*gather(sum(double(U(:)))) - M0)/abs(M0);   % relative, as in the bench table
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
    E  = double(gather(h^3*(sum(Eq(:), 'double')/N^3 + 0.25*sum(U(:).^4, 'double'))));
end

function out = esym(k2, kx2, hu, r, beta)
    out = ((1-r)/2 - k2 + 0.5*k2*k2 + 0.5*beta*kx2) * (real(hu)^2 + imag(hu)^2);
end

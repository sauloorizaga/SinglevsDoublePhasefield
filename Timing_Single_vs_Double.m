%% Timing_Single_vs_Double.m
% Speed test: SINGLE vs DOUBLE precision for a 3D phase-field step on the GPU.
% Cahn-Hilliard, stabilized convex-splitting step (same Fourier-space structure as RCS/BHM):
%   Uh = ( Uh - dt*K2.*fftn(U.^3 - U) + dt*S*K2.*Uh ) ./ (1 + dt*(S*K2 + eps^2*K2.^2))
% Same grid, same initial data, same number of steps, only the precision changes.
% For each N: time per step in double, in single, speedup, peak memory.
% If a size does not fit (double at large N) it prints FAILED and continues.

clear; clc;

%% ---- PARAMETERS -----------------------------------------
Nlist  = [256 384 512 768 1024];   % grids to test (N^3)
nsteps = 30;                       % timed steps per run
nwarm  = 3;                        % warm-up steps (not timed)
L      = 2*pi;
eps    = 0.05;
S      = 2;
dt     = 0.01;

gpu = gpuDevice(1);
fprintf('GPU: %s  (%.1f GB total)\n', gpu.Name, gpu.TotalMemory/1e9);
fprintf('%-6s | %-12s | %-12s | %-8s | %-10s | %-10s\n', ...
    'N', 'double s/step', 'single s/step', 'speedup', 'GB dbl', 'GB sgl');
fprintf('%s\n', repmat('-', 1, 72));

results = [];
for N = Nlist
    tD = NaN; tS = NaN; mD = NaN; mS = NaN;
    for prec = ["double" "single"]
        reset(gpu); gpu = gpuDevice(1);                        % clean device for every run
        try
            [t, m] = runCH(N, prec, nsteps, nwarm, L, eps, S, dt, gpu);
            if prec == "double", tD = t; mD = m; else, tS = t; mS = m; end
        catch ME
            fprintf('%-6d | %s FAILED: %s\n', N, prec, ME.message);
        end
    end
    fprintf('%-6d | %-12.4f | %-12.4f | %-8.2f | %-10.1f | %-10.1f\n', ...
        N, tD, tS, tD/tS, mD, mS);
    results = [results; N, tD, tS, tD/tS, mD, mS]; %#ok<AGROW>
end
reset(gpu);
gname = regexprep(gpu.Name, '[^A-Za-z0-9]+', '_');                      % NEW: GPU name (RTX PRO, H100, A100...)
save(sprintf('Timing_Single_vs_Double_%s.mat', gname), ...
    'results', 'Nlist', 'nsteps', 'eps', 'S', 'dt', 'gname');           % NEW: one .mat per GPU

%% ---- PLOT -----------------------------------------------
figure(1); clf; set(gcf, 'Color', 'w', 'Position', [100 100 1000 420]);
subplot(1,2,1);
loglog(results(:,1), results(:,2), 'o-', 'LineWidth', 1.5); hold on;
loglog(results(:,1), results(:,3), 's-', 'LineWidth', 1.5);
xlabel('N'); ylabel('seconds per step'); grid on;
legend('double', 'single', 'Location', 'NorthWest');
title(sprintf('CH 3D on %s', gpu.Name));
subplot(1,2,2);
semilogx(results(:,1), results(:,4), 'o-', 'LineWidth', 1.5);
xlabel('N'); ylabel('speedup (double / single)'); grid on;
title('Single precision speedup');
saveas(gcf, sprintf('Timing_Single_vs_Double_%s.png', gname));       % NEW: figure saved per GPU

%% ==========================================================
%% LOCAL FUNCTIONS
%% ==========================================================
function [tstep, peak] = runCH(N, prec, nsteps, nwarm, L, eps, S, dt, gpu)
    memUsed = @() (gpu.TotalMemory - gpu.AvailableMemory)/1e9;
    k   = gpuArray(cast(2*pi/L*[0:N/2, -N/2+1:-1], prec));
    K2  = reshape(k.^2, N,1,1) + reshape(k.^2, 1,N,1) + reshape(k.^2, 1,1,N);
    clear k
    den = 1 + cast(dt, prec)*(cast(S, prec)*K2 + cast(eps^2, prec)*K2.^2);
    a   = cast(dt, prec);  b = cast(dt*S, prec);

    gpurng(1);                                                 % same initial data in both precisions
    U  = cast(0.05*(2*rand(N,N,N,'double','gpuArray') - 1), prec);
    Uh = fftn(U);
    peak = memUsed();

    for n = 1:nwarm + nsteps
        if n == nwarm + 1, wait(gpu); t0 = tic; end
        Uh = (Uh - a*K2.*fftn(U.^3 - U) + b*K2.*Uh)./den;
        U  = real(ifftn(Uh));
        peak = max(peak, memUsed());
    end
    wait(gpu);
    tstep = toc(t0)/nsteps;
    if ~strcmp(classUnderlying(U), char(prec)), warning('U is not %s!', prec); end
end
%% Timing_SDM_v3.m
% Speed and mass test: DOUBLE vs SINGLE vs MIXED precision, 3D Cahn-Hilliard on the GPU.
% Stabilized convex-splitting step (same Fourier-space structure as RCS/BHM):
%   Uh = ( Uh - dt*K2.*fftn(U.^3 - U) + dt*S*K2.*Uh ) ./ (1 + dt*(S*K2 + eps^2*K2.^2))
%
% Fair comparison: in ALL three modes the Fourier-space update is fused in one
% GPU kernel (arrayfun); only the precision of the arrays changes.
%   double : everything in double
%   single : everything in single
%   mixed  : hat U (the accumulator, the only state carried between steps) in double;
%            ifftn, U, the nonlinear term, its fftn and the symbols K2, den in single.
%            Mass is the k = 0 mode of hat U: K2(0) = 0 and den(0) = 1 exactly,
%            so single-precision round-off never reaches it.
% Same grid, same initial data, same number of steps in all modes.
% If a size does not fit it prints FAILED and continues.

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
fprintf('%-6s | %-10s | %-10s | %-10s | %-6s | %-6s | %-9s | %-9s | %-9s\n', ...
    'N', 'dbl s/step', 'sgl s/step', 'mix s/step', 'D/S', 'D/M', 'mass dbl', 'mass sgl', 'mass mix');
fprintf('%s\n', repmat('-', 1, 100));

modes   = ["double" "single" "mixed"];
results = [];                      % [N, t(D S M), GB(D S M), mass drift(D S M)]
for N = Nlist
    t = NaN(1,3); m = NaN(1,3); dm = NaN(1,3);
    for j = 1:3
        reset(gpu); gpu = gpuDevice(1);                        % clean device for every run
        try
            [t(j), m(j), dm(j)] = runCH(N, modes(j), nsteps, nwarm, L, eps, S, dt, gpu);
        catch ME
            fprintf('%-6d | %s FAILED: %s\n', N, modes(j), ME.message);
        end
    end
    fprintf('%-6d | %-10.4f | %-10.4f | %-10.4f | %-6.2f | %-6.2f | %-9.1e | %-9.1e | %-9.1e\n', ...
        N, t(1), t(2), t(3), t(1)/t(2), t(1)/t(3), dm(1), dm(2), dm(3));
    results = [results; N, t, m, dm]; %#ok<AGROW>
end
reset(gpu);
gname = regexprep(gpu.Name, '[^A-Za-z0-9]+', '_');
save(sprintf('Timing_SDM_v3_%s.mat', gname), 'results', 'Nlist', 'nsteps', 'eps', 'S', 'dt', 'gname');

%% ---- PLOT -----------------------------------------------
figure(1); clf; set(gcf, 'Color', 'w', 'Position', [100 100 1000 420]);
Nr = results(:,1);
subplot(1,2,1);
loglog(Nr, results(:,2), 'o-', Nr, results(:,3), 's-', Nr, results(:,4), 'd-', 'LineWidth', 1.5);
xticks(Nr); xticklabels(string(Nr));
xlabel('N  (grid N^3)'); ylabel('seconds per step'); grid on;
legend('double', 'single', 'mixed', 'Location', 'NorthWest');
title(sprintf('CH 3D on %s', gpu.Name));
subplot(1,2,2);
semilogx(Nr, results(:,2)./results(:,3), 'o-', Nr, results(:,2)./results(:,4), 'd-', 'LineWidth', 1.5);
xticks(Nr); xticklabels(string(Nr));
xlabel('N  (grid N^3)'); ylabel('speedup over double'); grid on;
legend('single', 'mixed', 'Location', 'NorthWest');
title('Speedup over double precision');
saveas(gcf, sprintf('Timing_SDM_v3_%s.png', gname));

%% ==========================================================
%% LOCAL FUNCTIONS
%% ==========================================================
function [tstep, peak, mdrift] = runCH(N, mode, nsteps, nwarm, L, eps, S, dt, gpu)
    memUsed = @() (gpu.TotalMemory - gpu.AvailableMemory)/1e9;
    fieldPrec = "double"; if mode == "single", fieldPrec = "single"; end   % precision of hat U
    symPrec   = "double"; if mode ~= "double", symPrec   = "single"; end   % precision of K2, den

    k   = gpuArray(cast(2*pi/L*[0:N/2, -N/2+1:-1], symPrec));
    K2  = reshape(k.^2, N,1,1) + reshape(k.^2, 1,N,1) + reshape(k.^2, 1,1,N);
    clear k
    den = 1 + cast(dt, symPrec)*(cast(S, symPrec)*K2 + cast(eps^2, symPrec)*K2.^2);
    a   = cast(dt, fieldPrec);  b = cast(dt*S, fieldPrec);

    gpurng(1);                                             % same initial data in all modes
    U  = cast(0.05*(2*rand(N,N,N,'double','gpuArray') - 1), fieldPrec);
    M0 = gather(sum(double(U), 'all'))/N^3;                % initial mass of each run, in double
    Uh = fftn(U);
    if mode == "mixed", clear U; end                       % mixed: only hat U is kept
    peak = memUsed();

    for n = 1:nwarm + nsteps
        if n == nwarm + 1, wait(gpu); t0 = tic; end
        if mode == "mixed"
            Us  = real(ifftn(single(Uh)));                 % ifftn and U in single
            NLs = fftn(Us.^3 - Us);  clear Us              % nonlinear term in single
            Uh  = arrayfun(@mixedUpdate, Uh, K2, den, NLs, a, b);  clear NLs   % update in double
        else
            NL = fftn(U.^3 - U);
            Uh = arrayfun(@fusedUpdate, Uh, K2, den, NL, a, b);  clear NL      % same fused kernel
            U  = real(ifftn(Uh));
        end
        peak = max(peak, memUsed());
    end
    wait(gpu);
    tstep = toc(t0)/nsteps;
    Uf = real(ifftn(double(Uh)));                          % final field in double, for the mass only
    mdrift = abs(gather(sum(Uf, 'all'))/N^3 - M0);
end

function out = fusedUpdate(uh, k2, d, nl, a, b)
    % fused update, all inputs in the same precision (double or single)
    out = (uh - a*k2*nl + b*k2*uh) / d;
end

function out = mixedUpdate(uh, k2, d, nl, a, b)
    % fused mixed-precision update: k2, d, nl (single) are cast to double inside the kernel
    out = (uh - a*double(k2)*double(nl) + b*double(k2)*uh) / double(d);
end

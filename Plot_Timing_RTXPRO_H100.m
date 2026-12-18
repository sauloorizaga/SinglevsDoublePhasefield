%% Plot_Timing_RTXPRO_H100.m
% NEW: one clean timing figure for the paper (Section 5), RTX PRO 6000 and H100 NVL together.
% Data: Table 2 of the draft (Timing_Single_vs_Double.m, CH CS step, 30 timed steps after 3 warm-up).
% Left : seconds per step vs N, double (solid) and single (dashed).
% Right: speedup of single precision (double / single).

clear; clc;

N = [256 384 512 768 1024];

% RTX PRO 6000 Blackwell Max-Q (96 GB, 300 W)
tD_rtx = [0.0069 0.0251 0.0566 0.2608 1.4556];
tS_rtx = [0.0024 0.0090 0.0212 0.0705 0.2947];

% H100 NVL (94 GB, 400 W)
tD_h   = [0.0022 0.0082 0.0176 0.0910 0.7991];
tS_h   = [0.0012 0.0044 0.0096 0.0399 0.1369];

cR = [0.00 0.45 0.74];      % RTX PRO: blue
cH = [0.85 0.33 0.10];      % H100: orange

figure(1); clf; set(gcf, 'Color', 'w', 'Position', [100 100 1200 460]);

%% Left: time per step
subplot(1,2,1);
loglog(N, tD_rtx, 'o-',  'Color', cR, 'LineWidth', 2, 'MarkerSize', 7); hold on;
loglog(N, tS_rtx, 'o--', 'Color', cR, 'LineWidth', 2, 'MarkerSize', 7, 'MarkerFaceColor', cR);
loglog(N, tD_h,   's-',  'Color', cH, 'LineWidth', 2, 'MarkerSize', 7);
loglog(N, tS_h,   's--', 'Color', cH, 'LineWidth', 2, 'MarkerSize', 7, 'MarkerFaceColor', cH);
xticks(N); xticklabels(string(N)); xlim([230 1130]);
grid on; set(gca, 'FontSize', 13);
xlabel('$N$ \ (grid $N^3$)', 'Interpreter', 'latex', 'FontSize', 15);
ylabel('Seconds per step', 'Interpreter', 'latex', 'FontSize', 15);
legend('RTX PRO 6000, double', 'RTX PRO 6000, single', 'H100 NVL, double', 'H100 NVL, single', ...
       'Location', 'NorthWest', 'FontSize', 11);
title('Time per step', 'FontSize', 15);

%% Right: speedup of single precision
subplot(1,2,2);
plot(N, tD_rtx./tS_rtx, 'o-', 'Color', cR, 'LineWidth', 2, 'MarkerSize', 7, 'MarkerFaceColor', cR); hold on;
plot(N, tD_h./tS_h,     's-', 'Color', cH, 'LineWidth', 2, 'MarkerSize', 7, 'MarkerFaceColor', cH);
set(gca, 'XScale', 'log'); xticks(N); xticklabels(string(N)); xlim([230 1130]); ylim([1 6.5]);
grid on; set(gca, 'FontSize', 13);
xlabel('$N$ \ (grid $N^3$)', 'Interpreter', 'latex', 'FontSize', 15);
ylabel('Speedup (double / single)', 'Interpreter', 'latex', 'FontSize', 15);
legend('RTX PRO 6000', 'H100 NVL', 'Location', 'NorthWest', 'FontSize', 11);
title('Single-precision speedup', 'FontSize', 15);

saveas(gcf, 'Timing_RTXPRO_H100.png');

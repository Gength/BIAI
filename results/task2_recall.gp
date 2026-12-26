# Run from the repository root with gnuplot results/task2_recall.gp
set terminal pngcairo size 1600,650 font "DejaVu Sans,18" background rgb "#ffffff" noenhanced
set output "results/task2_recall.png"
set datafile separator ","
set datafile columnheaders
set multiplot
set xrange [0.7:15.3]
set yrange [0:100]
set ytics 25 format "%.0f%%" textcolor rgb "#475569" nomirror out scale 0
set xtics (1, 3, 6, 9, 12, 15) textcolor rgb "#475569" nomirror out scale 0
set grid ytics lc rgb "#dae1e7" lw 1.5
set border 1 lc rgb "#adb8c3" lw 1.4
set xlabel "Epoch" textcolor rgb "#475569"
set style line 1 lc rgb "#006c77" lw 4.5 pt 7 ps 1.1
set style line 2 lc rgb "#bc4c17" lw 4.5 pt 5 ps 1.05
set style line 3 lc rgb "#52607a" lw 3 dt (6,4)
set label 10 "Task 2    /    V3 validation recall" at screen 0.035,0.924 left font "DejaVu Sans Bold,24" tc rgb "#152d40"
set key at screen 0.98,0.959 right top horizontal maxrows 1 samplen 2 spacing 1 width 0 tc rgb "#334155"
set lmargin at screen 0.084
set rmargin at screen 0.477
set bmargin at screen 0.18
set tmargin at screen 0.745
set arrow 1 from 6,0 to 6,100 nohead ls 3 back
set label 11 'x64' at graph 0,1.125 font "DejaVu Sans Bold,20" tc rgb "#152d40"
data = 'results/task2_epochs.csv'
plot data u (strcol(1) eq 'v3' && strcol(2) eq 'x64' ? $3 : 1/0):($11*100) w lp ls 1 t "O2", \
     data u (strcol(1) eq 'v3' && strcol(2) eq 'x64' ? $3 : 1/0):($12*100) w lp ls 2 t "O3", \
     NaN w lines ls 3 t "Selected epoch"
unset key
unset label 10
set label 11 'arm64' at graph 0,1.125 font "DejaVu Sans Bold,20" tc rgb "#152d40"
set lmargin at screen 0.575
set rmargin at screen 0.969
plot data u (strcol(1) eq 'v3' && strcol(2) eq 'arm64' ? $3 : 1/0):($11*100) w lp ls 1, \
     data u (strcol(1) eq 'v3' && strcol(2) eq 'arm64' ? $3 : 1/0):($12*100) w lp ls 2
unset multiplot
unset output

# Эксперименты

1. [Карта целевого однопикового состояния при исходных параметрах](01_initial-pulse-outcomes/initial-outcomes.ipynb)
2. [Длительная эволюция при исходных параметрах](02_initial-pulse-dynamics/long-time-evolution.ipynb)
3. [Достижение целевого однопикового состояния при изменении накачки и отстройки](03_equation-outcome-maps/outcome-maps.ipynb)
4. [Длительная эволюция при изменённых параметрах](04_equation-long-time-dynamics/long-time-dynamics.ipynb)
5. [PINN для односолитонного режима](05_pinn-single-soliton/single-soliton-pinn.ipynb)
6. [Адаптивное семплирование RAD для PINN](06_pinn-rad-sampling/pinn-rad-sampling.ipynb)
7. [Число пространственных гармоник при обучении PINN](07_pinn-spatial-harmonics/pinn-spatial-harmonics.ipynb)
8. [Численная проверка модели Паскуази](08_pasquazi-validation/pasquazi-validation.ipynb)
9. [Когда PINN теряет точность при увеличении временного горизонта](09_pinn-error-dynamics/pinn-error-dynamics.ipynb)
10. [Трансферное обучение PINN при увеличении временного горизонта](10_pinn-time-transfer/pinn-time-transfer.ipynb)
11. [Ступенчатое обучение PINN по амплитуде импульса](11_pinn-pulse-parameters/pinn-pulse-parameters.ipynb)
12. [Прямое и ступенчатое обучение PINN при равном бюджете](12_pinn-training-strategies/pinn-training-strategies.ipynb)
13. [Ступенчатое обучение PINN в двухсолитонном режиме](13_pinn-multisoliton/pinn-multisoliton.ipynb)
14. [Диагностика плато при обучении PINN](14_pinn-plateau/pinn-plateau.ipynb) ([конфигурация](14_pinn-plateau/plateau.yaml), [запуск и журналы](../README.md#диагностика-обучения-pinn), [ветки 14.2-14.4](../README.md#продолжение-с-архивного-шага-в-эксперименте-14))
15. [Воспроизводимость PINN и вычисление tanh на GPU](15_pinn-reproducibility/pinn-reproducibility.ipynb) ([PyTorch](15_pinn-reproducibility/check_tanh.py), [CUDA](15_pinn-reproducibility/check_tanh.cu), [повтор обучения](15_pinn-reproducibility/replay.py))
16. [Плато PINN и продолжение комплексного поля методом SSFM](16_pinn-ssfm-restarts/pinn-ssfm-restarts.ipynb)

К эксперименту 5: [перенос PINN на другой временной интервал](05_pinn-single-soliton/time-transfer.md) — математический вывод преобразования весов, сохраняющего предсказание комплексного поля при смене нормировки времени.

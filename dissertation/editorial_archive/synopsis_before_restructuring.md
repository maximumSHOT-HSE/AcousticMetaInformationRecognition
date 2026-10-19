## Synopsis/content.tex

```latex
\subsection*{Общая характеристика работы}

\newcommand{\actuality}{\underline{\textbf{Актуальность темы.}}}
\newcommand{\thoroughness}{\underline{\textbf{Степень разработанности темы.}}}
\newcommand{\aim}{\underline{\textbf{Целью}}}
\newcommand{\tasks}{\underline{\textbf{задачи}}}
\newcommand{\methods}{\underline{\textbf{Методы исследования.}}}
\newcommand{\defpositions}{\underline{\textbf{Основные положения, выносимые на~защиту:}}}
\newcommand{\novelty}{\underline{\textbf{Научная новизна:}}}
\newcommand{\pracinfluence}{\underline{\textbf{Практическая значимость}}}
\newcommand{\theorinfluence}{\underline{\textbf{Теоретическая значимость}}}
\newcommand{\reliability}{\underline{\textbf{Достоверность}}}
\newcommand{\probation}{\underline{\textbf{Апробация работы.}}}
\newcommand{\contribution}{\underline{\textbf{Личный вклад.}}}
\newcommand{\publications}{\underline{\textbf{Публикации.}}}
\newcommand{\object}{\underline{\textbf{Объект исследования.}}}
\newcommand{\subject}{\underline{\textbf{Предмет исследования.}}}
\newcommand{\compliance}{\underline{\textbf{Соответствие паспорту специальности.}}}

\input{common/characteristic} % Характеристика работы по структуре во введении и в автореферате не отличается (ГОСТ Р 7.0.11, пункты 5.3.1 и 9.2.1), потому её загружаем из одного и того же внешнего файла, предварительно задав форму выделения некоторым параметрам

%Диссертационная работа была выполнена при поддержке грантов ...

%\underline{\textbf{Объем и структура работы.}} Диссертация состоит из~введения, четырех глав, заключения и~приложения. Полный объем диссертации \textbf{ХХХ}~страниц текста с~\textbf{ХХ}~рисунками и~5~таблицами. Список литературы содержит \textbf{ХХX}~наименование.

%\newpage
\subsection*{Содержание работы}

\textbf{В первой главе} выполнен обзор предметной области исследования.





\textbf{В разделе~\ref{into_asr}} рассмотрена фундаментальная задача распознавания речи (ASR). Показано, что современные высокоточные системы ASR достигают впечатляющих результатов за счёт использования архитектур с миллиардами параметров (Whisper, Google USM, Qwen-Audio), обученных на сотнях тысяч часов аудиоданных. Такие модели требуют огромных вычислительных ресурсов как для обучения, так и для инференса, что делает их непригодными для развёртывания на низкоресурсных устройствах. Рассмотрены ключевые архитектурные подходы: CTC, attention-based модели, трансформерные архитектуры (Conformer) и RNN-Transducer, а также стандартные метрики оценки качества (WER, CER, WAcc).

\textbf{В разделе~\ref{intro_asr_on_device}} проанализирована задача распознавания речи непосредственно на низкоресурсных устройствах. Показано, что классический облачный пайплайн голосового управления (споттер $\to$ отправка аудио на сервер $\to$ ASR $\to$ выполнение команды) имеет фундаментальные ограничения: зависимость от постоянного интернет-соединения, проблемы конфиденциальности пользовательских данных, а также высокие требования к энергопотреблению и вычислительным ресурсам на устройстве. Обоснована необходимость разработки on-device решений, способных работать в условиях вариативности акустической среды (шум, реверберация) и индивидуальных особенностей пользователей (акцент, пол, возраст). Сформулирована ключевая задача работы: распознавание аудиометаинформации из звука (биометрия, акустическая сцена, звуковые события) с минимальными вычислительными затратами для последующего улучшения качества ASR.















% Задачи распознавания метаинформации из звука . . . . . . . . . . 21
\textbf{В разделе \ref{intro_tasks}} проведён анализ ключевых задач извлечения метаинформации из аудиосигнала, образующих технологический фундамент для современных систем человеко-машинного взаимодействия (HCI). Определена роль каждой задачи в прикладных сценариях: классификация акустической сцены (ASC) и детектирование звуковых событий (SED) для понимания окружающего контекста; распознавание речи (ASR) и речевых команд (SCR) для речевого интерфейса; детектирование речевой активности (VAD) для сегментации потока; аудиобиометрия (определение пола — GC и возраста — AC) для идентификации пользователя. Установлено, что успешная реализация этих функций на низкоресурсных устройствах требует создания высокоэффективных и компактных алгоритмов обработки звука.













% 1.2 Компактные нейронные сети для работы в условиях ограниченных ресурсов
\textbf{В разделе \ref{intro_low_complexity_models}} обосновывается необходимость разработки компактных нейронных сетей, обусловленная широким распространением ресурсно-ограниченных интеллектуальных устройств (смартфонов, умных колонок, носимых гаджетов, IoT-сенсоров). Определены ключевые требования к он-девайс обработке звука: низкая задержка, конфиденциальность данных и энергоэффективность. Сформулировано определение компактной нейронной сети как модели, удовлетворяющей заданным аппаратным ограничениям по объёму памяти, вычислительной сложности (MACs) и потреблению энергии при сохранении приемлемой точности решения целевых аудиозадач. Приведён обзор существующих компактных решений для каждой из базовых задач аудиоаналитики (ASC, SED, SCR, VAD, GC, AC) с указанием достижимых показателей точности и размера модели. Выделены базовые архитектурные паттерны (CNN и CRNN с GRU), лежащие в основе подобных решений. Сделан вывод, что проектирование эффективных моделей для умных устройств является задачей оптимизации компромисса «точность–сложность» в условиях жёстких ресурсных лимитов.

% 1.3 Методы построения компактных нейронных сетей
\textbf{Раздел \ref{intro_build_small_models}} посвящён анализу современных методов оптимизации и сжатия нейронных сетей, направленных на преодоление аппаратных ограничений интеллектуальных устройств. Систематизированы ключевые подходы: квантизация весов и активаций; разреженного обучения, включая теоретическую основу в виде гипотезы «лотерейного билета» (LTH); проектирование специализированных архитектурных блоков (например, depthwise separable свёрток); автоматизированный нейроархитектурный поиск (NAS); а также многозадачное обучение (MTL) как способ повышения параметрической эффективности. Отмечены достоинства и недостатки каждого метода, в частности, высокая вычислительная стоимость NAS. Подчёркнуто, что несмотря на развитость области, методы целенаправленной оптимизации рекуррентных компонентов, таких как GRU, для задач аудиоанализа (VAD, SED) остаются малоизученными. Сделан вывод о комплексном характере задачи построения компактных моделей, требующем комбинации алгоритмических приёмов с учётом доменной специфики и целевой платформы.

% 1.4 Методы многозадачного обучения нейронных сетей
\textbf{В разделе \ref{intro_mtl_methods}} представлен обзор парадигмы многозадачного обучения (MTL). Рассмотрены два основных направления применения многозадачного обучения: 1) повышение точности моделей за счёт синергии задач в крупных архитектурах (например, Qwen-Audio); 2) повышение параметрической эффективности систем для низкоресурсных устройств. Проанализированы алгоритмы обучения моделей многозадачного обучения, направленные на балансировку задач и минимизацию негативной интерференции, и отмечено, что стратегии переиспользования данных между задачами остаются малоизученными. Описана концепция иерархического многозадачного обучения для моделирования сложных взаимосвязей. Особое внимание уделено совместному применению многозадачного обучения и методов сжатия (на примере LT4REC), а также выявленной ключевой проблеме — отсутствию методов для автоматического определения эффективной стратегии разделения параметров между задачами в компактной модели многозадачного обучения. Сформулирована концепция синергии задач, которая связана с выбором числа общих слоев, и отмечена нетривиальность решения этой задачи. Сделан вывод о необходимости создания метода, интегрирующего анализ синергии, автоматическое проектирование архитектуры и сжатие для построения эффективных компактных многозадачных моделей.

% 1.5 Постановка цели и задач диссертации
\textbf{В разделе \ref{intro_aim_and_tasks}} сформулированы цель и задачи диссертации.











 \textbf{Вторая глава} посвящена задаче детектирования звуковых событий (SED) для низкоресурсных устройств. Актуальность обусловлена тем, что современные высокоточные системы используют ансамбли трансформеров (PaSST, BEATs, ATST) с миллиардами параметров, что исключает их on-device развёртывание. Целью главы является разработка метода сжатия архитектуры CRNN, в которой основной объём параметров сосредоточен в рекуррентном декодере.

В разделе~\ref{sec:classic_sed} представлена постановка задачи обнаружения звуковых событий (SED) и критический анализ современных подходов. Формально описан стандартный конвейер обработки: входной аудиосигнал $X$ преобразуется в последовательность логарифмических мел-спектрограмм, которые кодируются энкодером $E_{\theta_E}$ в последовательность векторных представлений $Q$, а затем декодируются рекуррентным декодером $D_{\theta_D}$ в выходные вероятности $Y \in \mathbf{R}^{N \times C}$, где $N$ — число временных кадров, $C$ — число классов событий. Проведено сравнение ресурсоёмких SOTA-методов, основанных на ансамблях крупных трансформеров (PaSST, BEATs, ATST с миллиардами параметров), и более компактных CRNN-архитектур. Установлено, что ключевым узлом для сжатия в CRNN является рекуррентный декодер. В качестве базового элемента декодера выбран управляемый рекуррентный блок (GRU). Представлены его уравнения работы (\ref{eq:gru1}–\ref{eq:gru4}) и выполнен анализ параметрической сложности: для GRU со скрытым размером $H$ и входной размерностью $D$ количество параметров составляет $\mathcal{O}(HD + H^2)$. Сделан вывод о необходимости разработки метода, снижающего квадратичную компоненту $H^2$.

В разделе~\ref{sec:compress_gru} предложен оригинальный метод сжатия, заключающийся в замене одного GRU с размером $H$ на ансамбль из $k$ независимых GRU (голов) с размером $h = H/k$. Концептуальная основа метода синтезирует три принципа: 1) низкоранговую адаптацию (LoRa) — декомпозицию полносвязных преобразований; 2) ансамблирование — использование нескольких слабых моделей вместо одной сильной; 3) механизм многоголового внимания — параллельную обработку в разных подпространствах представлений. Выходы всех голов конкатенируются, формируя итоговое скрытое состояние размерности $H$, совместимое с последующими слоями. Доказано, что данное преобразование снижает параметрическую сложность декодера с $\mathcal{O}(DH + H^2)$ до $\mathcal{O}(DH + H^2/k)$ за счёт разложения квадратичного члена $H^2$ на $k$ слагаемых $(H/k)^2$.

В разделе~\ref{sec:exp_compress_gru} представлена подробная экспериментальная процедура и количественные результаты оценки метода. Эксперименты проводились на наборе данных DESED (DCASE Task 4) с 10 классами событий. Аудиосигналы преобразовывались в 128-канальные логарифмические мел-спектрограммы (окно 128 мс, шаг 10 мс). Энкодер — семиблочная CNN с последовательным увеличением числа каналов (конфигурации приведены в таблице 2.8). Обучение проводилось с дистилляцией знаний от SOTA-учителя, использованием MSE-лосса, оптимизатора AdamW и косинусного расписания скорости обучения ($\text{lr}_{\max}=10^{-4}$). Для оценки использовались метрики $F_1$-score (с допуском 200 мс) и PSDS.

Были исследованы конфигурации моделей $M_W(k)$, где $W$ — изначальный размер модели в миллионах параметров в одноголовом режиме ($k=1$), а $k$ — количество голов ($2, 4, 8$). Ключевые результаты:

\begin{itemize}
    \item
    Сжатие с сохранением или улучшением точности: Для модели $M_5$ (5 млн параметров при $k=1$) конфигурация $M_5(8)$ (8 голов) показала рост $F_1$-score с $61.07\%$ до $62.53\%$ и PSDS с $0.4905$ до $0.4979$ при сокращении размера до 3.2 млн параметров.

    \item
    Эффективность против увеличения скрытой размерности: Стратегия многоголовости оказалась эффективнее простого масштабирования модели (увеличения width). Например, $M_5(8)$ (3.2 млн параметров) превзошла по точности модель $M_{3.5}(1)$ (3.5 млн параметров), полученную увеличением ширины сети.

    \item
    Зависимость от размера модели: Эффективность метода возрастала с увеличением $W$. Для небольших моделей ($M_2$) при $k=8$ наблюдалось снижение точности, тогда как для более крупных ($M_{3.5}$, $M_5$) многоголовость давала прирост.

    \item
    Влияние внешних признаков: При использовании дополнительных 768-мерных эмбеддингов от модели BEATs, разделение GRU на головы приводило к снижению качества (падение $F_1$-score на ~$1\%$ для $M_5(8)$), что указывает на изменение роли декодера при наличии мощных входных представлений.
\end{itemize}

В разделе~\ref{sec:compress_gru_limit} систематизированы ограничения проведённого исследования: 1) рассмотрены только CNN-энкодеры и GRU-декодеры, без учёта трансформеров, Conformer или LSTM; 2) обучение проводилось с использованием дистилляции знаний, что оставляет открытым вопрос об эффективности метода при полностью контролируемом обучении; 3) все головы в ансамбле имели одинаковый скрытый размер, тогда как разнородный ансамбль может быть более эффективным; 4) не исследовалось влияние метода на модели большой ёмкости. Определены соответствующие перспективные направления для будущих исследований.























\textbf{В главе~\ref{chapt3}} диссертации была поставлена и решена задача разработки и сравнительного анализа алгоритмов обучения для компактной многозадачной нейронной сети, предназначенной для совместного решения задач классификации акустических сцен (Acoustic Scene Classification, ASC) и детектирования звуковых событий (Sound Event Detection, SED) в условиях вычислительных ограничений, аналогичных требованиям международного конкурса DCASE.

В разделах~\ref{sec:classic_asc_sed},\ref{sec:mean_teacher} была проведена детальная постановка проблемы. Проанализированы две ключевые задачи аудиоаналитики, являющиеся стандартными бенчмарками: DCASE Task 1 (ASC) с жёсткими ограничениями на сложность модели (не более 128 КБ параметров и 30 млн операций MACs) и DCASE Task 4 (SED), где обучение проводится на частично размеченных данных с применением алгоритма Mean Teacher. Установлено, что существующие решения (CP-Mobile для ASC и CRNN с Mean Teacher для SED) являются узкоспециализированными. Показано, что создание единой компактной модели для обеих задач осложнено фундаментальными различиями в их постановках: ASC является задачей классификации целого односекундного фрагмента, а SED — задачей плотного предсказания с временной локализацией событий в десятисекундной записи, что влечёт несовпадение оптимальных архитектур, гиперпараметров и стратегий обучения. В разделе обоснована необходимость разработки новых алгоритмов многозадачного обучения, способных эффективно управлять градиентной интерференцией и использовать синергию между задачами в условиях ограниченной ёмкости модели.

В разделах~\ref{sec:classic_mtl_algos},~\ref{sec:proposed_mtl_train_algos} проведён систематический анализ классических парадигм многозадачного обучения — Soft Parameter Sharing (SoftMTL) и Hard Parameter Sharing с поочерёдным обучением (HardMTL). Для SoftMTL, основанного на минимизации взвешенной суммы потерь, выявлен ключевой недостаток — конфликт градиентов от различных задач при их совместном обновлении, ведущий к сходимости в субоптимальные точки в компактных сетях. Для HardMTL, изолирующего градиенты задач во времени, отмечены проблемы нестабильности и катастрофического забывания ранее усвоенных навыков.

На основе выявленных ограничений в работе предложены и формально описаны два новых авторских алгоритма. Первый, \textbf{Cross-Hard MTL (CrossMTL)}, интегрирует принцип стабилизации предсказаний из алгоритма Mean Teacher в схему HardMTL. Алгоритм использует пару моделей-«близнецов» (студент и учитель с параметрами, обновляемыми по правилу экспоненциального скользящего среднего). Ключевым нововведением является введение члена \textbf{кросс-задачных потерь согласованности}, который вычисляется как расхождение между выходами декодера \textit{одной} задачи на студенте и учителе при подаче на вход данных от \textit{другой} задачи. Это позволяет использовать данные каждой задачи для косвенной регуляризации и улучшения представлений, связанных со второй задачей, тем самым увеличивая эффективность использования обучающей выборки и стимулируя синергию. Второй предложенный алгоритм, \textbf{Sequential Freeze MTL (FreezeMTL)}, представляет собой предельный случай последовательного обучения. Его процедура состоит из двух фаз: (1) полное обучение модели на задаче-источнике; (2) заморозка параметров общего кодировщика и дообучение \textit{только} декодера для задачи-приёмника. Данный подход полностью исключает градиентную интерференцию на этапе адаптации и позволяет экспериментально исследовать гипотезу об асимметричном трансфере знаний, в частности, о том, что кодировщик, обученный на более сложной и информационно насыщенной задаче SED, способен извлекать более универсальные признаки, пригодные и для решения ASC.

В разделе~\ref{sec:mtl_train_algos_exps} представлено подробное экспериментальное исследование. Описана используемая компактная архитектура, объединяющая общий CNN-кодировщик (128 КБ), линейный декодер для ASC и декодер на основе двунаправленного GRU для SED. Суммарный размер модели составил 633,5K параметров, что удовлетворяет требованиям компактности. Обучение проводилось на официальных данных DCASE 2023 с применением аугментаций (SpecAugment). Методология включала сравнительный анализ шести стратегий: SoftMTL, HardMTL, их модификации с кросс-дистилляцией (CrossSoftMTL, CrossHardMTL) и два варианта FreezeMTL с разным порядком задач ($ASC \rightarrow SED$ и $SED \rightarrow ASC$).

Ключевые результаты показали, что:
1)  Наивный SoftMTL дал наихудший результат по ASC (37.59\%), подтвердив наличие деструктивного градиентного конфликта.
2)  HardMTL улучшил точность ASC до 40.92\%, а его интеграция с кросс-дистилляцией в алгоритме CrossHardMTL привела к дальнейшему росту точности по обеим задачам (42.30\% ASC, 39.96\% SED), доказав эффективность предложенного механизма переиспользования данных.
3)  Алгоритм FreezeMTL ярко продемонстрировал асимметрию трансфера. Порядок $ASC \rightarrow SED$ привёл к катастрофическому падению качества SED (30.74\% F1-score), что указывает на непригодность признаков, извлечённых для глобальной классификации, для задачи локализации.
4)  Обратный порядок $SED \rightarrow ASC$ оказался исключительно эффективным. Модель достигла рекордной для многозадачной постановки точности SED (45.86\% F1-score), превзойдя отдельный baseline (43.30\%), и сохранила высокую точность ASC (42.44\%), близкую к уровню специализированной модели (42.90\%). Этот результат является центральным и подтверждает выдвинутую гипотезу о возможности построения синергичной компактной модели, где обучение на сложной задаче SED формирует универсальный кодировщик, обеспечивающий позитивный трансфер на задачу ASC.

Таким образом, в главе~\ref{chapt3} были предложены, теоретически обоснованы и экспериментально валидированы два новых алгоритма многозадачного обучения для аудиоанализа. Экспериментально показано, что алгоритм FreezeMTL в конфигурации $SED \rightarrow ASC$ позволяет создать компактную многозадачную модель, которая не только обеспечивает выигрыш в параметрической (на 7.8\% меньше параметров) и вычислительной (на 40\% меньше операций) эффективности по сравнению с ансамблем специализированных моделей, но и демонстрирует синергетический эффект, повышая абсолютную точность на обеих решаемых задачах.



































\textbf{В главе~\ref{chapt5}}    решается задача автоматического синтеза архитектуры компактной многозадачной нейронной сети, адаптированной к условиям жёстких ограничений на вычислительные ресурсы. Целью является разработка метода, который преодолевает ключевые недостатки существующих подходов к иерархическому многозадачному обучению (HMTL) и сжатию моделей на основе гипотезы «лотерейного билета» (LTH).

В разделе~\ref{sec:classic_hmtl} проведён систематический анализ классических методов иерархического многозадачного обучения. Выполнена классификация подходов иерархического многозадачного обучения на методы, основанные на предварительном знании структуры задач, и методы автоматического построения иерархии. Для каждой категории проанализированы ключевые работы, выявлены их преимущества и фундаментальные ограничения. Установлено, что основные проблемы современных методов иерархического многозадачного обучения заключаются в необходимости априорных знаний о зависимостях между задачами, сложности масштабирования на разнородные задачи и отсутствии универсальных алгоритмов построения эффективной иерархии для условий ограниченных ресурсов.

В разделе~\ref{sec:classic_compress_nn_base_on_lth} исследованы классические методы сжатия нейронных сетей на основе гипотезы о лотерейных билетах. Проанализированы различные стратегии разреженного обучения по уровню гранулярности, критериям важности параметров и времени применения. Особое внимание уделено адаптации гипотезы «лотерейного билета» для многозадачного обучения. Рассмотрен специализированный метод LT4REC для рекомендательных систем и выявлены его критические ограничения: требование отдельных проходов инференса для каждой задачи и сложность масштабирования на CNN-архитектуры. Сделан вывод, что прямое применение существующих методов гипотезы «лотерейного билета» для построения компактных многозадачных моделей недостаточно эффективно.

В разделе~\ref{sec:comb_hmtl_lth} сформулирован и детально описан предложенный метод построения архитектуры компактной многозадачной сети. Основная идея метода заключается в комбинации контролируемого архитектурного проектирования и последующей автоматической оптимизации паттерна разделения параметров. Метод основан на двух ключевых этапах: 1) выборе глубины общего кодировщика на основе анализа синергии задач, 2) применении неструктурированного величинного разреженного обучения (MTL-LTH) к предварительно обученной модели для автоматического выявления эффективной структуры разделяемых параметров. В разделе представлены формальное описание метода, сравниваемые стратегии (LT4REC, MTL-LTH, Prefix Sharing, Large-to-Small) и обоснование их выбора для экспериментальной оценки.

В разделе~\ref{sec:exp_hmtl_lth} представлена комплексная экспериментальная оценка предложенного метода. Эксперименты проведены на наборе задач аудиоклассификации: определение пола, возраста и распознавание речевых команд с использованием датасетов Mozilla Common Voice и Google Speech Commands V2. Разработана и введена метрика Accuracy Reduction (AR) для комплексной оценки многозадачных моделей. Экспериментально исследованы: 1) влияние глубины общего кодировщика на производительность многозадачного обучения, 2) сравнительная эффективность различных стратегий разреженного обучения, 3) влияние ёмкости задач-специфичных декодеров на итоговое качество модели. Результаты показали, что пик эффективности достигается при конфигурации $c_4$ с четырьмя общими слоями, при которой достигается минимальное снижение точности (AR = $-1.3\%$). Наиболее эффективной стратегией разреженного обучения оказался метод MTL-LTH, который при применении к архитектуре $c_4$ сохраняет компактность модели (около 30K параметров) при минимальной деградации производительности.

\noindent\textbf{Основные научные результаты главы:}
\begin{enumerate}
    \item Установлена и количественно подтверждена нелинейная зависимость эффективности многозадачного обучения от глубины разделения параметров, что демонстрирует существование наиболее эффективной точки баланса между синергией и интерференцией задач.
    \item Предложен новый метод автоматического построения архитектуры компактной многозадачной сети, основанный на синергии принципов иерархического многозадачного обучения и гипотезы «лотерейного билета», который не требует априорного знания иерархии задач.
    \item Экспериментально показано, что комбинированный подход, сочетающий архитектурные ограничения (выбор глубины общего кодировщика) с последующей автоматической оптимизацией весов через неструктурированное разреженное обучение, превосходит по эффективности как чисто ручные методы проектирования архитектуры, так и автоматические методы поиска «выигрышных билетов», применённые к неудачным базовым архитектурам.
    \item Разработан практический пайплайн построения компактных многозадачных моделей, обеспечивающий создание архитектур с числом параметров на уровне однозадачных аналогов при сохранении конкурентной производительности по всем решаемым задачам.
\end{enumerate}

Таким образом, в главе~\ref{chapt5} решена задача автоматического построения архитектуры компактной многозадачной нейронной сети, что подтверждено теоретическим обоснованием, разработкой метода и его комплексной экспериментальной оценкой. Полученные результаты подтверждают эффективность предложенного комбинированного подхода для создания ресурсоэффективных многозадачных моделей, развертываемых в условиях ограниченных вычислительных ресурсов.



\section*{Заключение}
\input{common/concl}


















% Во \underline{\textbf{введении}} обосновывается актуальность исследований, проводимых в рамках данной диссертационной работы, приводится обзор научной литературы по изучаемой проблеме, формулируется цель, ставятся задачи работы, сформулированы научная новизна и практическая значимость представляемой работы.

% \underline{\textbf{Первая глава}} посвящена ...

%  картинку можно добавить так:
% \begin{figure}[ht] 
%   \center
%   \includegraphics [scale=0.27] {latex}
%   \caption{Подпись к картинке.} 
%   \label{img:latex}
% \end{figure}

% Формулы в строку без номера добавляются так:
% \[ 
%   \lambda_{T_s} = K_x\frac{d{x}}{d{T_s}}, \qquad
%   \lambda_{q_s} = K_x\frac{d{x}}{d{q_s}},
% \]

% \underline{\textbf{Вторая глава}} посвящена исследованию 

% \underline{\textbf{Третья глава}} посвящена исследованию 

% В \underline{\textbf{четвертой главе}} приведено описание 

% В \underline{\textbf{заключении}} приведены основные результаты работы, которые заключаются в следующем:
% \input{common/concl}

% %\newpage
% При использовании пакета \verb!biblatex! список публикаций автора по теме
% диссертации формируется в разделе <<\publications>>\ файла
% \verb!../common/characteristic.tex!  при помощи команды \verb!\nocite! 

% \ifthenelse{\equal{\thebibliosel}{0}}{% Встроенная реализация с загрузкой файла через движок bibtex8
%   \renewcommand{\refname}{\large \authorbibtitle}
%   \nocite{*}
%   \insertbiblioauthor                          % Подключаем Bib-базы
%   %\insertbiblioother   % !!! bibtex не умеет работать с несколькими библиографиями !!!
% }{% Реализация пакетом biblatex через движок biber
%   \insertbiblioauthor                          % Подключаем Bib-базы
%   \insertbiblioother
% }

```

## Synopsis/content_eng.tex

```latex
\subsection*{General characterization of the work}

\newcommand{\actualityeng}{\underline{\textbf{Motivation.}}}
\newcommand{\thoroughnesseng}{\underline{\textbf{State of the field.}}}
\newcommand{\aimeng}{\underline{\textbf{The research object of the study}}}
\newcommand{\taskseng}{\underline{\textbf{following tasks}}}
\newcommand{\methodseng}{\underline{\textbf{Research methods.}}}
\newcommand{\defpositionseng}{\underline{\textbf{The main provisions submitted for defense:}}}
\newcommand{\noveltyeng}{\underline{\textbf{Scientific novelty:}}}
\newcommand{\pracinfluenceeng}{\underline{\textbf{Practical significance}}}
\newcommand{\theorinfluenceeng}{\underline{\textbf{Theoretical significance}}}
\newcommand{\reliabilityeng}{\underline{\textbf{Reliability of scientific achievements}}}
\newcommand{\probationeng}{\underline{\textbf{Approbation of the work}}}
\newcommand{\contributioneng}{\underline{\textbf{The personal contribution}}}
\newcommand{\publicationseng}{\underline{\textbf{Publications}}}
\newcommand{\objecteng}{\underline{\textbf{The object of research}}}
\newcommand{\subjecteng}{\underline{\textbf{The subject of research}}}
\newcommand{\complianceeng}{\underline{\textbf{Compliance with the passport of the specialty}}}

\input{common/characteristic_eng}



\subsection*{Сontent of the thesis}

\textbf{In the first chapter}, an overview of the research subject area is provided.






\textbf{In Section~\ref{into_asr},} the fundamental task of automatic speech recognition (ASR) is considered. It is shown that modern high-precision ASR systems achieve impressive results through the use of architectures with billions of parameters (Whisper, Google USM, Qwen-Audio), trained on hundreds of thousands of hours of audio data. Such models require enormous computational resources for both training and inference, making them unsuitable for deployment on resource-constrained devices. The key architectural approaches are considered: CTC, attention-based models, transformer architectures (Conformer), and RNN-Transducer, as well as standard quality assessment metrics (WER, CER, WAcc).

\textbf{In Section~\ref{intro_asr_on_device},} the task of speech recognition directly on resource-constrained devices is analyzed. It is shown that the classic cloud-based voice control pipeline (wake word detector $\to$ sending audio to the server $\to$ ASR $\to$ command execution) has fundamental limitations: dependence on a constant Internet connection, user data privacy concerns, as well as high energy consumption and computational requirements on the device. The necessity of developing on-device solutions capable of operating under varying acoustic environments (noise, reverberation) and individual user characteristics (accent, gender, age) is substantiated. The key task of the work is formulated: recognition of metadata from audio (biometrics, acoustic scene, sound events) with minimal computational cost for subsequent improvement of ASR quality.






\textbf{In Section \ref{intro_tasks}}, an analysis of the key tasks of extracting metadata from audio signals, which form the technological foundation for modern human-computer interaction (HCI) systems, is conducted. The role of each task in applied scenarios is defined: acoustic scene classification (ASC) and sound event detection (SED) for understanding the surrounding context; automatic speech recognition (ASR) and speech command recognition (SCR) for voice interfaces; voice activity detection (VAD) for stream segmentation; audio biometrics (gender classification — GC and age classification — AC) for user identification. It is established that the successful implementation of these functions on resource-constrained devices requires the creation of highly efficient and compact audio processing algorithms.

\textbf{In Section \ref{intro_low_complexity_models}}, the necessity of developing compact neural networks, driven by the widespread adoption of resource-constrained intelligent devices (smartphones, smart speakers, wearable gadgets, IoT sensors), is justified. Key requirements for on-device audio processing are defined: low latency, data privacy, and energy efficiency. A compact neural network is defined as a model that meets specified hardware constraints on memory size, computational complexity (MACs), and energy consumption while maintaining acceptable accuracy for the target audio tasks. An overview of existing compact solutions for each of the basic audio analytics tasks (ASC, SED, SCR, VAD, GC, AC) is provided, indicating achievable accuracy metrics and model sizes. Foundational architectural patterns (CNN and CRNN with GRU) underlying such solutions are highlighted. It is concluded that designing efficient models for smart devices is a task of optimizing the "accuracy-complexity" trade-off under stringent resource limits.

\textbf{Section \ref{intro_build_small_models}} is devoted to the analysis of modern methods for optimizing and compressing neural networks aimed at overcoming hardware limitations of intelligent devices. Key approaches are systematized: weight and activation quantization; parameter pruning, including the theoretical basis of the Lottery Ticket Hypothesis (LTH); design of specialized architectural blocks (e.g., depthwise separable convolutions); automated neural architecture search (NAS); and multi-task learning (MTL) as a way to increase parametric efficiency. The advantages and disadvantages of each method are noted, particularly the high computational cost of NAS. It is emphasized that despite the maturity of the field, methods for targeted optimization of recurrent components, such as GRU, for audio analysis tasks (VAD, SED) remain understudied. The conclusion is drawn that the task of building compact models is complex, requiring a combination of algorithmic techniques considering domain specificity and the target platform.

\textbf{In Section \ref{intro_mtl_methods}}, an overview of the multi-task learning (MTL) paradigm is presented. Two main directions of MTL application are considered: 1) improving model accuracy through task synergy in large architectures (e.g., Qwen-Audio); 2) improving the parametric efficiency of systems for resource-constrained devices. Algorithms for training MTL models aimed at balancing tasks and minimizing negative interference are analyzed, and it is noted that strategies for reusing data between tasks remain understudied. The concept of hierarchical MTL for modeling complex relationships is described. Special attention is given to the joint application of MTL and compression methods (using LT4REC as an example), as well as to the identified key problem — the lack of methods for automatically determining the optimal strategy for sharing parameters between tasks in a compact MTL model. The concept of task synergy, related to the choice of the number of shared layers, is formulated, and the non-triviality of solving this problem is noted. The conclusion is drawn about the need to create a method integrating synergy analysis, automatic architecture design, and compression for building efficient compact multi-task models.

\textbf{In Section \ref{intro_aim_and_tasks}}, the aim and objectives of the dissertation are formulated.

\textbf{The second chapter} is devoted to the task of sound event detection (SED) for resource-constrained devices. The relevance is due to the fact that modern high-precision systems use ensembles of transformers (PaSST, BEATs, ATST) with billions of parameters, precluding their on-device deployment. The aim of the chapter is to develop a method for compressing the CRNN architecture, where the main volume of parameters is concentrated in the recurrent decoder.

In Section \ref{sec:classic_sed}, the problem of sound event detection (SED) is formulated, and a critical analysis of modern approaches is presented. The standard processing pipeline is formally described: an input audio signal $X$ is converted into a sequence of log-mel spectrograms, which are encoded by an encoder $E_{\theta_E}$ into a sequence of vector representations $Q$, and then decoded by a recurrent decoder $D_{\theta_D}$ into output probabilities $Y \in \mathbf{R}^{N \times C}$, where $N$ is the number of time frames, $C$ is the number of event classes. Resource-intensive SOTA methods based on ensembles of large transformers (PaSST, BEATs, ATST with billions of parameters) and more compact CRNN architectures are compared. It is established that the key component for compression in CRNN is the recurrent decoder. The Gated Recurrent Unit (GRU) is selected as the basic decoder element. Its equations of operation (2.1–2.4) are presented, and its parametric complexity is analyzed: for a GRU with hidden size $H$ and input dimension $D$, the number of parameters is $\mathcal{O}(HD + H^2)$. The conclusion is drawn about the need to develop a method that reduces the quadratic component $H^2$.

In Section \ref{sec:compress_gru}, an original compression method is proposed, consisting of replacing one GRU with size $H$ with an ensemble of $k$ independent GRUs (heads) with size $h = H/k$. The conceptual foundation of the method synthesizes three principles: 1) low-rank adaptation (LoRa) — decomposition of fully connected transformations; 2) ensembling — using several weak models instead of one strong one; 3) the multi-head attention mechanism — parallel processing in different representation subspaces. The outputs of all heads are concatenated, forming a final hidden state of dimension $H$, compatible with subsequent layers. It is proven that this transformation reduces the parametric complexity of the decoder from $\mathcal{O}(DH + H^2)$ to $\mathcal{O}(DH + H^2/k)$ by decomposing the quadratic term $H^2$ into $k$ components $(H/k)^2$.

In Section \ref{sec:exp_compress_gru}, a detailed experimental procedure and quantitative evaluation results of the method are presented. Experiments were conducted on the DESED dataset (DCASE Task 4) with 10 event classes. Audio signals were converted into 128-channel log-mel spectrograms (window 128 ms, hop 10 ms). The encoder is a seven-block CNN with a sequential increase in the number of channels (configurations are given in Table 2.8). Training was performed with knowledge distillation from a SOTA teacher, using MSE loss, the AdamW optimizer, and a cosine learning rate schedule ($\text{lr}_{\max}=10^{-4}$). Evaluation metrics were $F_1$-score (with a tolerance of 200 ms) and PSDS.

Model configurations $M_W(k)$ were investigated, where $W$ is the initial model size in millions of parameters in the single-head mode ($k=1$), and $k$ is the number of heads ($2, 4, 8$). Key results:

\begin{itemize}
    \item Compression with preservation or improvement of accuracy: For model $M_5$ (5 million parameters with $k=1$), the $M_5(8)$ configuration (8 heads) showed an increase in $F_1$-score from $61.07\%$ to $62.53\%$ and PSDS from $0.4905$ to $0.4979$ while reducing the size to 3.2 million parameters.
    \item Efficiency compared to increasing hidden dimension: The multi-head strategy proved more effective than simply scaling the model (increasing width). For example, $M_5(8)$ (3.2 million parameters) outperformed the $M_{3.5}(1)$ model (3.5 million parameters) obtained by increasing network width.
    \item Dependence on model size: The method's effectiveness increased with $W$. For small models ($M_2$), with $k=8$, a decrease in accuracy was observed, whereas for larger models ($M_{3.5}$, $M_5$), multi-head provided an improvement.
    \item Influence of external features: When using additional 768-dimensional embeddings from the BEATs model, splitting the GRU into heads led to a decrease in quality (a drop in $F_1$-score of ~$1\%$ for $M_5(8)$), indicating a change in the decoder's role when powerful input representations are available.
\end{itemize}

In Section \ref{sec:compress_gru_limit}, the limitations of the conducted research are systematized: 1) only CNN encoders and GRU decoders were considered, without accounting for Transformers, Conformer, or LSTM; 2) training was performed using knowledge distillation, leaving open the question of the method's effectiveness under fully supervised learning; 3) all heads in the ensemble had the same hidden size, whereas a heterogeneous ensemble could be more effective; 4) the method's influence on large-capacity models was not investigated. Corresponding promising directions for future research are identified.

\textbf{In Chapter \ref{chapt3}}, the task of developing and comparatively analyzing training algorithms for a compact multi-task neural network intended for the joint solution of acoustic scene classification (ASC) and sound event detection (SED) tasks under computational constraints similar to the requirements of the international DCASE competition was set and solved.

In Sections \ref{sec:classic_asc_sed}, \ref{sec:mean_teacher}, a detailed problem statement was conducted. Two key audio analytics tasks, which are standard benchmarks, were analyzed: DCASE Task 1 (ASC) with strict constraints on model complexity (no more than 128 KB parameters and 30 million MAC operations) and DCASE Task 4 (SED), where training is performed on partially labeled data using the Mean Teacher algorithm. It was established that existing solutions (CP-Mobile for ASC and CRNN with Mean Teacher for SED) are highly specialized. It was shown that creating a single compact model for both tasks is complicated by fundamental differences in their formulations: ASC is a task of classifying an entire one-second fragment, while SED is a dense prediction task with temporal localization of events in a ten-second recording, leading to a mismatch of optimal architectures, hyperparameters, and training strategies. The section justifies the need to develop new multi-task learning algorithms capable of effectively managing gradient interference and utilizing synergy between tasks under conditions of limited model capacity.

In Sections \ref{sec:classic_mtl_algos}, \ref{sec:proposed_mtl_train_algos}, a systematic analysis of classical multi-task learning (MTL) paradigms — Soft Parameter Sharing (SoftMTL) and Hard Parameter Sharing with sequential training (HardMTL) — is conducted. For SoftMTL, based on minimizing a weighted sum of losses, a key drawback is identified — gradient conflict from different tasks during their joint update, leading to convergence to suboptimal points in compact networks. For HardMTL, which isolates task gradients in time, problems of instability and catastrophic forgetting of previously acquired skills are noted.

Based on the identified limitations, two new original algorithms are proposed and formally described in the work. The first, \textbf{Cross-Hard MTL (CrossMTL)}, integrates the prediction stabilization principle from the Mean Teacher algorithm into the HardMTL scheme. The algorithm uses a pair of "twin" models (student and teacher with parameters updated by the exponential moving average rule). The key innovation is the introduction of the \textbf{cross-task consistency loss} term, which is computed as the divergence between the outputs of the decoder for \textit{one} task on the student and teacher when fed data from \textit{another} task. This allows using data from each task to indirectly regularize and improve representations related to the second task, thereby increasing the efficiency of using the training sample and stimulating synergy. The second proposed algorithm, \textbf{Sequential Freeze MTL (FreezeMTL)}, represents an extreme case of sequential learning. Its procedure consists of two phases: (1) full training of the model on the source task; (2) freezing the parameters of the shared encoder and fine-tuning \textit{only} the decoder for the target task. This approach completely eliminates gradient interference at the adaptation stage and allows for experimental investigation of the hypothesis about asymmetric knowledge transfer, particularly that an encoder trained on a more complex and information-rich SED task can extract more universal features suitable for solving ASC.

In Section \ref{sec:mtl_train_algos_exps}, a detailed experimental study is presented. The used compact architecture, combining a shared CNN encoder (128 KB), a linear decoder for ASC, and a decoder based on a bidirectional GRU for SED, is described. The total model size was 633.5 thousand parameters, satisfying compactness requirements. Training was conducted on official DCASE 2023 data using augmentations (SpecAugment). The methodology included a comparative analysis of six strategies: SoftMTL, HardMTL, their modifications with cross-distillation (CrossSoftMTL, CrossHardMTL), and two variants of FreezeMTL with different task orders ($ASC \rightarrow SED$ and $SED \rightarrow ASC$).

Key results showed that:
1) Naive SoftMTL gave the worst result for ASC (37.59\%), confirming the presence of destructive gradient conflict.
2) HardMTL improved ASC accuracy to 40.92\%, and its integration with cross-distillation in the CrossHardMTL algorithm led to a further increase in accuracy for both tasks (42.30\% ASC, 39.96\% SED), proving the effectiveness of the proposed data reuse mechanism.
3) The FreezeMTL algorithm vividly demonstrated transfer asymmetry. The order $ASC \rightarrow SED$ led to a catastrophic drop in SED quality (30.74\% F1-score), indicating the unsuitability of features extracted for global classification for the localization task.
4) The reverse order $SED \rightarrow ASC$ proved exceptionally effective. The model achieved a record accuracy for the multi-task setup in SED (45.86\% F1-score), surpassing the separate baseline (43.30\%), and maintained high ASC accuracy (42.44\%), close to the level of the specialized model (42.90\%). This result is central and confirms the hypothesis about the possibility of building a synergistic compact model where training on the complex SED task forms a universal encoder that provides positive transfer to the ASC task.

Thus, in Chapter 3, two new multi-task learning algorithms for audio analysis were proposed, theoretically justified, and experimentally validated. It is proven that the FreezeMTL algorithm in the $SED \rightarrow ASC$ configuration allows the creation of a compact multi-task model that not only provides gains in parametric (7.8\% fewer parameters) and computational (40\% fewer operations) efficiency compared to an ensemble of specialized models but also demonstrates a synergistic effect, increasing absolute accuracy on both solved tasks.

\textbf{In Chapter \ref{chapt5}}, the task of automatic synthesis of a compact multi-task neural network architecture adapted to conditions of strict computational resource constraints is solved. The aim is to develop a method that overcomes the key shortcomings of existing approaches to hierarchical multi-task learning (HMTL) and model compression based on the Lottery Ticket Hypothesis (LTH).

In Section \ref{sec:classic_hmtl}, a systematic analysis of classical methods of hierarchical multi-task learning is conducted. HMTL approaches are classified into methods based on prior knowledge of task structure and methods for automatic hierarchy construction. For each category, key works are analyzed, and their advantages and fundamental limitations are identified. It is established that the main problems of modern HMTL methods lie in the need for prior knowledge about dependencies between tasks, the complexity of scaling to heterogeneous tasks, and the lack of universal algorithms for building an optimal hierarchy for resource-constrained conditions.

In Section \ref{sec:classic_compress_nn_base_on_lth}, classical methods for compressing neural networks based on the lottery ticket hypothesis are investigated. Various pruning strategies by granularity level, parameter importance criteria, and time of application are analyzed. Special attention is paid to the adaptation of LTH for multi-task learning. The specialized LT4REC method for recommender systems is considered, and its critical limitations are identified: the requirement for separate inference passes for each task and difficulty scaling to CNN architectures. The conclusion is drawn that the direct application of existing LTH methods for building compact multi-task models is insufficiently effective.

In Section \ref{sec:comb_hmtl_lth}, the proposed method for constructing the architecture of a compact multi-task network is formulated and described in detail. The main idea of the method is to combine controlled architectural design with subsequent automatic optimization of the parameter sharing pattern. The method is based on two key stages: 1) selecting the depth of the shared encoder based on task synergy analysis; 2) applying unstructured magnitude pruning (MTL-LTH) to a pre-trained model to automatically identify the optimal structure of shared parameters. The section presents a formal description of the method, compared strategies (LT4REC, MTL-LTH, Prefix Sharing, Large-to-Small), and justification for their selection for experimental evaluation.

In Section \ref{sec:exp_hmtl_lth}, a comprehensive experimental evaluation of the proposed method is presented. Experiments were conducted on a set of audio classification tasks: gender determination, age, and speech command recognition using the Mozilla Common Voice and Google Speech Commands V2 datasets. The Accuracy Reduction (AR) metric was developed and introduced for the comprehensive evaluation of multi-task models. The following were experimentally investigated: 1) the influence of shared encoder depth on MTL performance; 2) comparative effectiveness of various pruning strategies; 3) the influence of task-specific decoder capacity on final model quality. The results showed that the optimal configuration is $c_4$ with four shared layers, at which the minimal accuracy reduction is achieved (AR = $-1.3\%$). The most effective pruning strategy was the MTL-LTH method, which, when applied to the $c_4$ architecture, maintains model compactness (about 30 thousand parameters) with minimal performance degradation.

\noindent\textbf{Key scientific results of the chapter:}
\begin{enumerate}
    \item The nonlinear dependence of multi-task learning effectiveness on the depth of parameter sharing is established and quantitatively confirmed, demonstrating the existence of an optimal balance point between task synergy and interference.
    \item A new method for automatically building the architecture of a compact multi-task network based on the synergy of HMTL and LTH principles is proposed, which does not require prior knowledge of the task hierarchy.
    \item It is experimentally proven that the combined approach, combining architectural constraints (selection of shared encoder depth) with subsequent automatic optimization of the weight pattern through unstructured pruning (MTL-LTH), surpasses in efficiency both purely manual architecture design methods and automatic methods for searching "winning tickets" applied to unsuccessful base architectures.
    \item A practical pipeline for building compact multi-task models is developed, ensuring the creation of architectures with a number of parameters at the level of single-task analogues while maintaining competitive performance on all solved tasks.
\end{enumerate}

Thus, in Chapter~\ref{chapt5}, the task of automatically building the architecture of a compact multi-task neural network is solved, which is confirmed by theoretical justification, development of the method, and its comprehensive experimental evaluation. The obtained results confirm the effectiveness of the proposed combined approach for creating resource-efficient multi-task models deployable under conditions of limited computational resources.


\section*{Conclusion}
\input{common/concl_eng}

```
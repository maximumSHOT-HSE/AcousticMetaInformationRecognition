# Текст до структурной переработки

Редакционная копия для сопоставления; не включается в PDF. Численные результаты здесь не прошли проверку в едином новом протоколе.

## common/characteristic.tex

```latex
% ============================================================
% АКТУАЛЬНОСТЬ И ПОСТАНОВКА ЗАДАЧИ
% ============================================================

\actuality\ Современные интеллектуальные устройства должны обеспечивать взаимодействие с
пользователем с учётом не только содержания его речевого сообщения, но и
контекста происходящего вокруг него. Аудиосигнал при этом является источником
нескольких типов информации, которая может быть использована для адаптации
работы устройства.

В настоящей работе рассматривается задача распознавания аудиометаинформации,
то есть дополнительной информации, извлекаемой из аудиосигнала помимо его
непосредственного речевого содержания. Для интеллектуального устройства
аудиосигнал может рассматриваться одновременно как источник нескольких типов
информации:
\begin{itemize}
    \item кто говорит --- классификация пола (Gender Classification, GC) и
    классификация возраста (Age Classification, AC);
    \item где происходит взаимодействие --- классификация акустической сцены
    (Acoustic Scene Classification, ASC);
    \item какие события происходят вокруг пользователя --- детектирование
    звуковых событий (Sound Event Detection, SED);
    \item какую команду произносит пользователь --- распознавание речевых
    команд (Speech Command Recognition, SCR).
\end{itemize}

Перечисленные задачи характеризуют различные аспекты аудиосигнала и могут
рассматриваться как взаимодополняющие функции аудиоаналитики. При этом
непосредственная разработка полнофункциональной системы автоматического
распознавания речи (Automatic Speech Recognition, ASR) не является предметом
настоящего исследования. Задача ASR рассматривается как прикладной контекст,
в котором распознавание аудиометаинформации может выступать вспомогательным
механизмом адаптации обработки аудиосигнала. Предлагаемые методы могут быть
использованы в составе ASR-пайплайнов, однако влияние разработанных методов
непосредственно на качество полнофункционального ASR в настоящей работе не
исследуется.

Каждая из перечисленных задач может решаться отдельной специализированной
нейронной сетью. Однако такой подход требует хранения и выполнения нескольких
моделей одновременно. Для массовых потребительских устройств это является
существенным ограничением. Мобильные устройства, умные колонки, часы,
телевизоры, наушники и компоненты систем ``умного дома'' обладают
ограниченными вычислительными ресурсами, объёмом памяти и энергетическим
бюджетом. В отличие от серверных систем, такие устройства не рассчитаны на
постоянное выполнение крупных нейронных сетей.

При этом выполнение анализа непосредственно на устройстве
(\textit{on-device}) имеет ряд практических преимуществ: позволяет уменьшить
задержку обработки, снизить зависимость от сетевого соединения и ограничить
передачу пользовательских аудиоданных во внешние системы. Следовательно,
возникает противоречие между необходимостью реализации нескольких функций
аудиоаналитики и ограниченными вычислительными ресурсами конечного устройства.

\textbf{Предлагаемое решение} заключается в одновременном решении всех
рассматриваемых задач непосредственно на устройстве с помощью одной
компактной многозадачной нейронной сети. В рамках многозадачного обучения
(Multi-Task Learning, MTL) несколько задач решаются общей моделью с совместным
использованием части её параметров. Типичная многозадачная архитектура
включает общий кодировщик, формирующий представление входного аудиосигнала,
и специализированные декодеры для отдельных задач
\cite{liu2019end,ma2018modeling,misra2016cross,ruder2019latent}. Совместное
использование параметров потенциально позволяет уменьшить совокупные
требования к памяти и вычислениям по сравнению с независимым выполнением
специализированных моделей.

Однако переход от набора независимых моделей к единой многозадачной сети не
решает задачу полностью. Для реализации предлагаемой системы необходимо
последовательно преодолеть три взаимосвязанных барьера.

\textbf{Первый барьер --- высокая вычислительная сложность отдельных
компонентов модели.}

Даже отдельная компактная модель может содержать компоненты, определяющие
значительную часть её параметрической и вычислительной сложности. В
частности, для задачи детектирования звуковых событий используются модели,
включающие рекуррентный декодер. Анализ существующих решений для SED показывает,
что после замены крупного кодировщика на более компактный CNN значительная
часть обучаемых параметров может приходиться именно на RNN-декодер. В
рассматриваемой архитектуре используется GRU-декодер, поэтому его оптимизация
является естественным первым этапом построения компактной системы
аудиоаналитики.

Выбор задачи SED в качестве первого объекта исследования обусловлен двумя
причинами. Во-первых, SED является одной из основных задач анализа
аудиосигнала и позволяет получать информацию о происходящих вокруг
пользователя звуковых событиях без необходимости предварительно распознавать
речь. Во-вторых, используемый для SED рекуррентный декодер является
ресурсоёмким компонентом архитектуры, поэтому снижение его сложности
непосредственно связано с задачей построения компактной модели.

Таким образом, на первом этапе необходимо решить задачу оптимизации отдельной
модели: уменьшить число параметров и вычислительную сложность GRU-декодера,
сохранив качество решения задачи SED. Полученный результат создаёт основу для
дальнейшего объединения нескольких задач в одной модели.

\textbf{Второй барьер --- различие в разметке данных для различных задач.}

После снижения сложности отдельной модели возникает следующий вопрос:
каким образом совместно обучать несколько задач при наличии отдельных наборов
данных, размеченных преимущественно для соответствующей задачи. В настоящей
работе в качестве первого многозадачного сценария выбрана пара задач SED и
классификации акустической сцены ASC.

Выбор именно этой пары обусловлен тем, что обе задачи позволяют получать
информацию непосредственно из аудиосигнала и не требуют анализа речи. SED характеризует звуковые события, происходящие в аудиосцене,
тогда как ASC характеризует саму акустическую сцену, в которой происходит
взаимодействие. Таким образом, задачи дополняют друг друга и позволяют
исследовать совместное извлечение различных характеристик одного
аудиосигнала.

Дополнительным основанием для выбора данной пары является наличие
стандартизированных экспериментальных постановок и открытых наборов данных
для SED и ASC в рамках конференции DCASE. Это позволяет проводить
воспроизводимое сравнение различных стратегий многозадачного обучения.

При этом исходные наборы данных для SED и ASC имеют различную структуру
разметки: каждый набор содержит информацию преимущественно о своей задаче.
Следовательно, простое объединение данных и применение стандартного
многозадачного обучения не обеспечивает эффективного использования всей
доступной информации. Возникает необходимость разработки алгоритма обучения,
позволяющего использовать данные одной задачи для улучшения представлений,
формируемых общей частью модели для другой задачи.

Таким образом, второй этап исследования посвящён не дальнейшему уменьшению
отдельного компонента, а оптимизации самого процесса совместного обучения
задач SED и ASC при раздельной разметке исходных данных.

\textbf{Третий барьер --- выбор структуры многозадачной архитектуры.}

Увеличение количества совместно решаемых задач приводит к следующей проблеме.
В простой многозадачной архитектуре предполагается фиксированное разделение
параметров: часть сети является общей для всех задач, а после определённого
уровня формируются специализированные ветви. Однако различные задачи могут
требовать различной степени совместного использования признаков.

При одновременном обучении нескольких задач общая часть сети имеет
ограниченную ёмкость и используется всеми задачами. В результате задачи могут
конкурировать за общие параметры, что приводит к интерференции задач и
деградации качества отдельных предсказаний. Кроме того, заранее фиксированная
глубина общей части сети не обязательно соответствует характеру взаимосвязи
между рассматриваемыми задачами.

Эта проблема становится особенно существенной при переходе от двух задач к
расширенному набору функций аудиоаналитики. В настоящей работе на третьем
этапе рассматривается совместное решение пяти задач:
\begin{itemize}
    \item детектирование звуковых событий (SED);
    \item классификация акустической сцены (ASC);
    \item классификация пола (GC);
    \item классификация возраста (AC);
    \item распознавание речевых команд (SCR).
\end{itemize}

Таким образом, при таком количестве задач необходимо определить не только
способ их совместного обучения, но и структуру самой многозадачной сети:
какие параметры целесообразно использовать совместно, на каком уровне
следует разделять задачи и каким образом сократить число активных параметров
без существенной деградации качества.

Следовательно, третий этап исследования посвящён автоматизированному поиску
эффективной структуры компактной многозадачной архитектуры и определению
структуры разделения общих и специализированных параметров. 

Таким образом, последовательность рассмотренных барьеров определяет
структуру настоящего исследования:

\begin{enumerate}
    \item сначала необходимо уменьшить сложность отдельной ресурсоёмкой
    модели --- на примере задачи SED оптимизируется GRU-декодер;
    
    \item затем необходимо обеспечить эффективное совместное обучение
    нескольких задач при наличии раздельной разметки --- рассматривается
    совместное решение задач SED и ASC;
    
    \item наконец, при увеличении количества задач необходимо определить
    эффективную структуру самой многозадачной сети --- исследуется
    автоматизированное построение компактной архитектуры для совместного
    решения пяти задач SED, ASC, GC, AC и SCR.
\end{enumerate}

Таким образом, поставленная задача решается последовательно на трёх уровнях:
\textbf{оптимизация компонента модели отдельной задачи}
$\rightarrow$
\textbf{оптимизация совместного обучения}
$\rightarrow$
\textbf{оптимизация структуры многозадачной архитектуры}.

% ============================================================
% СТЕПЕНЬ РАЗРАБОТАННОСТИ
% ============================================================

\thoroughness\ Современные методы анализа аудиосигналов основаны преимущественно на
глубоких нейронных сетях. Для задач классификации акустических сцен и
детектирования звуковых событий применяются свёрточные, рекуррентные и
трансформерные архитектуры. При этом повышение качества часто сопровождается
увеличением числа параметров и вычислительной сложности модели, что
ограничивает возможность её использования непосредственно на устройствах
с ограниченными вычислительными ресурсами.

Для снижения вычислительной сложности применяются различные методы
компактного представления моделей, включая уменьшение числа параметров,
квантизацию, структурное и неструктурное разреживание, а также
дистилляцию знаний. Для задач аудиоаналитики также исследуются компактные
CNN и CRNN-архитектуры, ориентированные на низкую вычислительную сложность.

Отдельное направление связано с многозадачным обучением. Общая архитектура
позволяет нескольким задачам совместно использовать часть параметров, что
может уменьшить суммарные требования к памяти и вычислениям. Однако
эффективность такого подхода зависит от характера взаимодействия задач,
способа совместного обучения и структуры разделения параметров.

Одной из ключевых проблем MTL является интерференция задач, возникающая при
конкуренции различных задач за общие параметры модели. Для её уменьшения
используются различные стратегии балансировки обучения, 
разделения параметров и адаптивного определения степени их совместного
использования.

При этом последовательное увеличение числа совместно решаемых задач
усложняет выбор структуры многозадачной модели. Фиксированная архитектура
может не обеспечивать эффективное разделение представлений между задачами,
а ручной подбор структуры требует значительных вычислительных затрат.
Следовательно, актуальной является разработка методов автоматизированного
поиска эффективной структуры компактной многозадачной сети.

Таким образом, анализ существующих методов показывает наличие
последовательности задач, решение которых необходимо для построения
компактной многозадачной системы аудиоаналитики:
\begin{enumerate}
    \item оптимизация модели отдельной задачи;
    \item эффективное совместное обучение нескольких задач;
    \item автоматизированный выбор структуры разделения параметров;
\end{enumerate}

Именно эта последовательность определяет структуру дальнейшего исследования.

% ============================================================
% ЦЕЛЬ
% ============================================================

\aim\ данной работы является разработка методов построения, оптимизации и
многозадачного обучения компактных нейронных сетей для совместного
распознавания аудиометаинформации в условиях ограниченных вычислительных
ресурсов.

Для достижения поставленной цели необходимо решить следующие
\tasks:
\begin{enumerate}
    \item Проанализировать современные методы распознавания
    аудиометаинформации и подходы к построению компактных нейронных сетей
    для работы в условиях ограниченных вычислительных ресурсов.

    \item Разработать метод оптимизации нейронной сети для отдельной задачи
    распознавания аудиометаинформации на примере детектирования звуковых
    событий.

    \item Разработать алгоритм многозадачного обучения компактной нейронной
    сети для совместного решения задач детектирования звуковых событий и
    классификации акустической сцены.

    \item Разработать метод автоматизированного построения архитектуры
    компактной многозадачной нейронной сети с определением структуры
    разделения общих и специализированных параметров.

    \item Выполнить экспериментальные исследования предложенных методов и алгоритмов, а также сравнить полученные результаты с наилучшими опубликованными.
\end{enumerate}

% ============================================================
% МЕТОДЫ
% ============================================================

\methods

При выполнении исследования использовались методы глубокого обучения,
многозадачного обучения, дистилляции знаний, оптимизации архитектуры
нейронных сетей и разреженного обучения. Экспериментальные исследования
проводились на открытых наборах данных для задач аудиоаналитики с
использованием метрик, соответствующих рассматриваемым задачам.

Для оценки компактности моделей использовались число обучаемых параметров и
теоретическая вычислительная сложность. Экспериментальная оценка
эффективности методов проводилась посредством сравнения качества
предсказаний с соответствующими базовыми и специализированными моделями.

% ============================================================
% ОСНОВНЫЕ ПОЛОЖЕНИЯ
% ============================================================

\propositions

На защиту выносятся следующие основные \textbf{положения}:

\begin{enumerate}
    \item Метод оптимизации GRU-декодера для задачи детектирования звуковых
    событий, основанный на структурной декомпозиции рекуррентного декодера
    на несколько параллельных компактных блоков с уменьшенной размерностью
    скрытого состояния, позволяющий снизить число параметров и
    вычислительную сложность модели при сохранении качества решения задачи.

    \item Алгоритм многозадачного обучения компактной нейронной сети для
    совместного решения задач детектирования звуковых событий и
    классификации акустической сцены, использующий переиспользование данных
    одной задачи посредством механизма дистилляции знаний и позволяющий
    повысить эффективность совместного обучения при наличии раздельной
    разметки исходных наборов данных.

    \item Метод автоматизированной оптимизации компактной многозадачной нейронной сети, основанный на ограниченном поиске структуры разделения параметров между
    задачами и последующем разреженном обучении, позволяющий формировать
    компактные многозадачные модели для совместного решения нескольких задач аудиоаналитики.
\end{enumerate}

% ============================================================
% НАУЧНАЯ НОВИЗНА
% ============================================================

\novelty:\ разработка методов оптимизации компактных многозадачных моделей аудиоаналитики на трёх уровнях:
от оптимизации отдельного компонента модели до совместного обучения задач и автоматизированного определения структуры многозадачной архитектуры.

\begin{enumerate}
    \item Предложен метод структурной декомпозиции GRU-декодера для задачи детектирования звуковых событий, предусматривающий замену одного рекуррентного блока несколькими параллельными блоками с уменьшенной размерностью скрытого состояния.

    \item Разработан алгоритм многозадачного обучения, использующий дистилляцию знаний для передачи информации между задачами при наличии раздельной разметки исходных данных.

    \item Разработан метод автоматизированного определения структуры разделения параметров многозадачной модели за счет применения комбинации линейного поиска числа общих слоев и последующего разреженного обучения.
\end{enumerate}

% ============================================================
% ТЕОРЕТИЧЕСКАЯ ЗНАЧИМОСТЬ
% ============================================================

\textbf{Теоретическая значимость} работы заключается в развитии методов построения компактных многозадачных нейронных сетей применительно к задачам аудиоаналитики. Рассмотренные методы позволяют исследовать взаимосвязь между параметрической эффективностью отдельных компонентов модели, стратегиями совместного обучения и структурой разделения параметров в многозадачной архитектуре.

Полученные результаты развивают методологию построения компактных
многозадачных моделей для аудиоаналитики и могут служить основой для
дальнейшего исследования автоматизированного поиска архитектур при
ограниченной ёмкости модели.

% ============================================================
% ПРАКТИЧЕСКАЯ ЗНАЧИМОСТЬ
% ============================================================

\textbf{Практическая значимость} работы заключается в разработке методов, направленных на снижение числа параметров и теоретической вычислительной сложности нейронных сетей для задач аудиоаналитики. Это является необходимым условием для последующей реализации нескольких функций анализа аудиосигнала на устройствах с ограниченными вычислительными ресурсами.

Предложенные методы ориентированы на построение компактных моделей,
способных совместно решать несколько задач аудиоаналитики при ограниченной
ёмкости нейронной сети. Полученные результаты могут быть использованы при
проектировании on-device систем обработки аудиосигнала, в том числе в
качестве вспомогательных компонентов ASR-пайплайнов.

При этом непосредственное измерение времени выполнения и энергопотребления
на конкретных встраиваемых устройствах в настоящей работе не проводится.
Поэтому полученные результаты характеризуют прежде всего параметрическую
эффективность и теоретическую вычислительную сложность разработанных
моделей.

% ============================================================
% ДОСТОВЕРНОСТЬ
% ============================================================

\reliability\ полученных результатов обеспечивается использованием
открытых наборов данных и общепринятых экспериментальных протоколов,
сравнением предложенных методов с базовыми и специализированными моделями,
а также проведением серии вычислительных экспериментов.

Для оценки предложенных методов использовались стандартные для
рассматриваемых задач метрики качества. Результаты сопоставлялись с
альтернативными стратегиями построения и обучения моделей при
сопоставимых экспериментальных условиях.

% ============================================================
% ОБЪЕКТ ИССЛЕДОВАНИЯ
% ============================================================

\object\ Системы распознавания аудиометаинформации
из аудиосигнала с использованием глубоких нейронных сетей в условиях
ограниченных вычислительных ресурсов.

% ============================================================
% ПРЕДМЕТ ИССЛЕДОВАНИЯ
% ============================================================

\subject\ Методы и алгоритмы построения,
оптимизации и многозадачного обучения компактных нейронных сетей для
распознавания аудиометаинформации.

% ============================================================
% СООТВЕТСТВИЕ СПЕЦИАЛЬНОСТИ
% ============================================================

\compliance\ Содержание диссертации соответствует специальности 1.2.1 --- Искусственный
интеллект и машинное обучение (технические науки), поскольку работа
посвящена разработке и исследованию методов машинного обучения,
архитектур нейронных сетей и алгоритмов их оптимизации для анализа
аудиоданных.

% ============================================================
% АПРОБАЦИЯ
% ============================================================

\probation\ Основные результаты работы докладывались и обсуждались на научных
конференциях и семинарах, посвящённых машинному обучению, обработке аудиосигналов и искусственному интеллекту.

% ============================================================
% ЛИЧНЫЙ ВКЛАД
% ============================================================

\contribution\ Постановка задач исследования,
разработке предложенных методов и алгоритмов, реализации программных
компонентов, проведении вычислительных экспериментов, анализе полученных
результатов и подготовке научных публикаций по теме диссертации.

% ============================================================
% ПУБЛИКАЦИИ
% ============================================================

\publications\ Основные результаты по теме диссертации изложены в публикациях автора
\cite{surkov2025memory,сурков2024совместное,surkov2026one}. 
Результаты опубликованы в научных изданиях, индексируемых в базе данных
Scopus.
```

## common/characteristic_eng.tex

```latex
% % {\actualityeng}
% % The task of audio analytics, which involves extracting metadata of various types from an input audio signal, is crucial for modern intelligent systems. Relevant metadata includes speech content, speaker biometrics (age, gender), as well as contextual data about the acoustic scene, discrete audio events, and noise. Despite the existence of highly accurate solutions for this task, they are based on deep neural networks containing hundreds of millions of trainable parameters. Such models possess excessive computational complexity, making their practical application on devices with stringent resource constraints problematic.

% % This class of devices includes mass-market consumer electronics: mobile phones, smartwatches, TVs, speakers, and components of smart home ecosystems. For them, requirements of energy efficiency, low power consumption, and compactness are critical, directly determining the choice of hardware components with limited clock speeds, RAM, and persistent memory capacities. These components are not designed to run (perform inference of) large-scale neural network models. Concurrently, the growing proliferation of smart devices creates a steady market and technological demand for efficient audio data analysis systems capable of operating directly on the device (on-device). The advantages of on-device processing include minimal latency in decision-making, preservation of user data privacy (excluding transmission to the cloud), and increased device autonomy. Functionally, such systems are designed to enable natural human-computer interaction (HCI) by solving fundamental audio understanding tasks: voice activity detection (VAD), speech command recognition (SCR), speaker identification (gender classification, GC, and age classification, AC), as well as acoustic scene classification (ASC) and sound event detection (SED).

% % Currently, effective specialized models and optimization algorithms exist for solving each of these tasks individually. However, deploying a set of independent models on a single device leads to a linear increase in the total consumption of computational resources and memory, which is impractical under the mentioned constraints. A promising paradigm for solving this problem is Multi-Task Learning (MTL), which involves using shared model parameters to solve multiple tasks simultaneously. Nevertheless, modern powerful universal audio models, due to their high architectural complexity, are also unsuitable for deployment on end devices.

% % Thus, the relevance of this research is determined by the need to resolve the fundamental contradiction between the growing demand for automatic recognition of metadata from audio and the stringent hardware limitations of mass-market devices.

% % {\thoroughnesseng}
% % Modern methods for audio metadata recognition are predominantly based on the deep learning paradigm and demonstrate high accuracy in solving isolated tasks. The standard technological pipeline includes the stage of transforming the original audio signal into a mel-spectrogram followed by processing using convolutional (CNN) or convolutional-recurrent (CRNN) neural networks. A significant trend in recent years is the development of universal architectures, such as the hybrid Conformer model for speech recognition, BEATs, using self-supervised learning for audio event tasks, and large-scale multimodal systems like Qwen-Audio, capable of solving a wide range of tasks (automatic annotation, question answering, emotion analysis, and other audio metadata recognition tasks) within a single framework.

% % However, the most advanced (State-of-the-art, SOTA) solutions are characterized by exceptionally high computational complexity, ranging from tens of millions to billions of parameters, making them inapplicable for deployment on resource-constrained devices. Parallel research is actively conducted on creating compact models, as well as optimizing architectures for individual tasks — acoustic scene classification, sound event detection, and biometrics. This research includes developing specialized and optimized neural network blocks, applying weight quantization and network pruning (pruning) methods. Despite the progress achieved within individual tasks, these approaches remain highly specialized. Thus, an urgent problem is the development of universal neural network compression methods with broad applicability to heterogeneous audio processing tasks.

% % A promising direction for building resource-efficient audio understanding systems is Multi-Task Learning (MTL). This established machine learning paradigm allows a single model to solve several interrelated tasks simultaneously. A typical, so-called "flat," MTL architecture consists of a shared encoder that extracts a universal latent representation from the input data, and a set of lightweight specialized decoders, each processing the obtained encoded representation and converting it into final predictions for its specific task. This organization provides significant gains in computational efficiency through the repeated use of encoder outputs during inference. Formally, the parametric savings from using one encoder for $t$ tasks instead of $t$ independent models is estimated as $(t-1)|E|$, where $|E|$ is the number of encoder parameters, which is substantial since the encoder constitutes the main part of the model parameters. Empirical research confirms that joint training of synergistic tasks through the sharing of common features can improve the accuracy of each compared to isolated training.

% % Nevertheless, the successful adaptation of the MTL paradigm for creating compact models is associated with a number of unresolved methodological problems:

% % \begin{enumerate}
% %     \item Task interference (competition): In conditions of limited capacity of a compact network, weakly correlated or conflicting tasks can lead to performance degradation.
% %     \item Lack of a systematic methodology for determining optimal parameter sharing strategies in lightweight multi-task architectures.
% %     \item Suboptimality of learning algorithms: Existing methods for training multi-task models require adaptation to work under stringent resource constraints.
% % \end{enumerate}

% % Sparse training, based on the Lottery Ticket Hypothesis, is another powerful model optimization method. Using this method, a subset of trainable parameters in a neural network can be found whose removal does not lead to a decrease in prediction accuracy. This is achieved by iteratively removing (pruning) weights with low magnitude. This approach has proven highly effective for model compression in various fields, including natural language processing (NLP), computer vision (CV), and recommender systems, as well as in a number of individual audio processing tasks. However, its potential for creating ultra-compact multi-task models for audio analytics remains virtually unexplored.

% % {\aimeng} is to create methods for optimization and multi-task learning of neural networks to obtain compact models for recognizing metadata in audio for low-resource devices.

% % To achieve the set goal, the {\taskseng} had to be solved:
% % \begin{enumerate}
% %     \item Analyze modern methods for recognizing metadata in audio, as well as neural network optimization algorithms for their application in low-resource devices.
% %     \item Develop a compression method for the widely used CRNN architecture in audio processing tasks, based on ensembling a family of compact decoders.
% %     \item Develop a multi-task learning algorithm for compact neural networks.
% %     \item Develop method for constructing the architecture of a compact multi-task neural network.
% %     \item Conduct experimental studies of the proposed methods and algorithms, and compare the obtained results with the best published ones.
% % \end{enumerate}

% % {\methodseng}
% % The dissertation uses methods of machine learning, deep learning, conducting and analyzing computational experiments, digital signal processing, audio processing, methods of multi-task machine learning, and sparse machine learning methods.

% % \defpositionseng
% % \begin{enumerate}
% %     \item A method for optimizing CRNN architecture based on neural networks, characterized in that, in order to reduce the number of trainable network parameters and the number of arithmetic operations required for its application while maintaining the prediction accuracy of the model, ensembling of several (K) recurrent decoders with a reduced hidden state dimension by a factor of K is used.
% %     \item A neural network training algorithm based on multi-task learning, using the mean-teacher method, characterized in that, in order to increase the prediction accuracy of the model for each task, data from some tasks are reused to train the model to solve other tasks by applying knowledge distillation.
% %     % \item A method for constructing the architecture of a compact neural network based on hierarchical multi-task learning, characterized in that, in order to reduce the number of active trainable parameters while maintaining prediction accuracy, the model architecture is constructed based on a systematic analysis of pairwise synergy between the tasks being solved.
% %     \item A method for constructing the architecture of a compact neural network based on multi-task learning, relying on the lottery ticket hypothesis, characterized in that, in order to reduce the number of active trainable parameters, as well as the number of arithmetic operations per second, the number of shared layers and trainable parameters is selected using a combination of unstructured pruning and combinatorial-optimization tuning of shared parameters.
% % \end{enumerate}

% % \noveltyeng
% % \begin{enumerate}
% %     \item For the first time for audio processing tasks, a method of structural decomposition of the most resource-intensive component of CRNN — the recurrent decoder — into an ensemble of parallel lightweight blocks with proportionally reduced state dimension is proposed. This allows achieving a predictable, controlled reduction in the number of parameters and operations (proportional to the ensemble coefficient K) through a fundamentally different, initially economical architecture design, minimizing accuracy loss.
% %     \item An original adaptation of the semi-supervised Mean-Teacher paradigm for a cross-task distillation scenario is proposed. Unlike the standard use where teacher and student are trained on one task, in this algorithm, a teacher model stabilized on one task becomes a source of regularizing knowledge for training a student model on another task. This creates a soft mechanism for positive transfer and interference reduction without introducing additional parameters.
% %     % \item For the first time for the audio domain, a principle of hierarchical (tree-like) parameter sharing based on quantitative analysis of a matrix of pairwise synergy between tasks is proposed. Unlike a "flat" architecture with one shared encoder, the proposed method automatically groups synergistic tasks into clusters, for which dedicated shared sub-networks are created. These sub-networks, in turn, can have shared higher-level layers. Thus, the architecture is not set a priori but is derived from data on task interrelationships, allowing for a more flexible and efficient distribution of the model's limited parameters, minimizing conflict between weakly related tasks.
% %     \item A two-stage method is proposed, for the first time synthesizing the principle of "lottery tickets" with the task of architectural search for MTL. At the first stage (combinatorial tuning), the method searches not just for hyperparameters but for the optimal sharing topology: the depth of fully shared layers and branching points into task-specific paths. This solves the problem of choosing a parameter sharing strategy at the system level. At the second stage (adaptive sparsification), unstructured pruning is applied to the found optimal architecture. The part of weights not critical for all tasks is identified and removed. The method not only searches for which layers to make shared (stage 1) but also how to make these shared layers maximally sparse without compromising overall accuracy (stage 2).
% % \end{enumerate}

% % \theorinfluenceeng.
% % The work contributes to the fundamental aspects of MTL by systematically investigating and offering solutions to key problems under conditions of limited model capacity: task interference and the search for optimal parameter sharing strategies. The proposed algorithms (cross-task distillation, hierarchical sharing based on synergy) expand the methodological apparatus of the field. The work contributes to the formation of a theoretical basis for designing neural network architectures specifically optimized for the specifics of audio signals and multi-task scenarios. The proposed method of decoder ensembling and combinatorial-optimization search for topology is a contribution to the theory of neural architecture search (NAS) for the audio domain.

% % \pracinfluenceeng.
% % The practical significance lies in creating ready-made methodological and algorithmic solutions for implementing advanced audio understanding systems (command recognition, user identification, acoustic context analysis) in mass-market devices with limited resources — smartphones, smart speakers, wearable gadgets, and smart home components. The developed methods enable the implementation of complex scenarios of natural human-computer interaction directly on the device, ensuring low latency, preservation of data privacy, and high energy efficiency, which is a critical requirement for commercially successful products in the field of edge artificial intelligence.

% % \reliabilityeng.
% % The reliability of the obtained results is confirmed by the correct use of methods, justification of problem statements, and experimental studies covering the developed technologies and algorithms. The obtained results are recognized by the scientific community: published in articles and presented at conferences.

% % \objecteng.
% % The process of recognizing metadata from audio using deep neural networks under conditions of limited computational resources.

% % \subjecteng.
% % Methods and algorithms for constructing, training, and optimizing compact multi-task neural networks for audio metadata recognition.

% % \complianceeng.
% % According to the specialty passport 1.2.1 — "Artificial Intelligence and Machine Learning," the dissertation belongs to the research area "4. Development of methods, algorithms, and creation of artificial intelligence and machine learning systems for processing and analyzing natural language texts, for images, speech, biomedicine, and other special types of data."

% % \probationeng.
% % The main results of the work were reported at the following conferences:

% % \begin{itemize}
% %     \item The 2026 IEEE International Conference on Acoustics, Speech, and Signal Processing (ICASSP) (04.05.2026 - 08.05.2026, Barcelona, Spain)
% %     \item The 38th FRUCT Conference (05.11.2025 - 07.11.2025, Helsinki, Finland, online)
% %     \item The 37th FRUCT Conference (14.05.2025 - 16.05.2025, Helsinki, Finland, online)
% %     \item XIV Congress of Young Scientists (07.04.2025 - 11.04.2025)
% %     \item 54th Scientific and Educational-Methodological Conference of ITMO University (27.01.2025 - 31.01.2025)
% %     \item 53rd Scientific and Educational-Methodological Conference of ITMO University (29.01.2024 - 02.02.2024)
% % \end{itemize}

% % \contributioneng.
% % All work on the dissertation topic was carried out personally by the author of this dissertation without assistance from co-authors.

% % \publicationseng.
% % The main results on the dissertation topic are presented in 3 publications. Of these, 3 are published in journals indexed in the Scopus citation database.













% {\actualityeng}
% The task of automatic speech recognition (ASR) is one of the fundamental problems in audio signal processing and artificial intelligence, aiming to convert speech signals into text. Modern high-precision ASR systems achieve impressive results through the use of very large models: for instance, OpenAI's Whisper model contains about 1.5 billion parameters, Google USM family models have over 2 billion parameters and are trained on hundreds of thousands of hours of audio data covering more than 300 languages. Large multimodal systems such as Qwen-Audio also include powerful ASR components. These models require enormous computational resources: training uses clusters of hundreds and thousands of GPUs, and inference requires high-performance servers. However, there is a growing demand for deploying speech recognition systems directly on resource-constrained devices — smartphones, smart speakers, wearable gadgets, and smart home components. An important subtask is speech command recognition (SCR), which involves reliably and quickly recognizing a small fixed set of commands ("turn on the light", "turn off the music", "increase the volume"). Unlike full-scale ASR, SCR operates with a limited vocabulary, which makes the task fundamentally simpler and gives rise to the hypothesis that it can be solved directly on the device without resorting to cloud services. In the classic cloud-based voice control pipeline, the device sends the audio stream to a remote server for speech recognition; however, this approach has serious limitations: dependence on a constant Internet connection, privacy concerns, high energy consumption requirements, and data transmission delays. Furthermore, devices operate in diverse acoustic environments (quiet rooms, noisy offices, busy streets, background music), and users may have different acoustic characteristics (different age, gender, accent, voice timbre), which significantly complicates the task of universal recognition.

% To overcome these limitations and improve recognition quality both on-device and in cloud systems, a promising approach is to enrich the acoustic signal with additional information about the environment and the user. Such information includes speaker biometric characteristics (gender, age), acoustic scene class (where the conversation takes place), and background events (e.g., construction noise or the sound of breaking glass). This additional information, which we refer to in this work as metadata, allows recognition models to adapt to specific conditions and improve their accuracy. Metadata recognition tasks from audio are crucial for modern intelligent systems: acoustic scene classification (ASC) aims to determine the general environmental context; sound event detection (SED) involves identifying and temporally localizing specific discrete sounds; voice activity detection (VAD) serves as an important preprocessing step for energy saving; audio biometrics (GC, AC) deals with identifying speaker characteristics. It is important to note that many of these tasks, unlike full-scale ASR, can also be solved using a limited set of classes or features, making them potentially suitable for on-device implementation. Moreover, on-device metadata recognition opens new usage scenarios: for example, smart speakers can analyze sounds in the home and recognize anomalous events — such as breaking glass, alarms, a baby crying, or other potentially dangerous incidents — which requires continuous analysis of the acoustic environment directly on the device. Despite the existence of high-precision solutions for these tasks, they are based on deep neural networks containing hundreds of millions of trainable parameters. Such models have excessive computational complexity, making their practical application on devices with stringent resource constraints problematic.

% This class of devices includes mass-market consumer electronics: mobile phones, smart speakers (such as Sber Salut, Amazon Echo, Yandex Station), smartwatches, televisions, headphones, and components of smart home ecosystems. For them, requirements of energy efficiency, low power consumption, and compactness are critical, directly determining the choice of hardware components with limited clock speeds, RAM, and persistent memory capacities. These components are not designed to run large-scale neural network models. Concurrently, the growing proliferation of smart devices creates a steady market and technological demand for efficient audio data analysis systems capable of operating directly on the device (on-device). The advantages of on-device processing include minimal latency in decision-making, preservation of user data privacy, and increased device autonomy.

% Currently, effective specialized models and optimization algorithms exist for solving each of these tasks individually. However, deploying a set of independent models on a single device leads to a linear increase in the total consumption of computational resources and memory, which is impractical under the mentioned constraints. A promising paradigm for solving this problem is Multi-Task Learning (MTL), which involves using shared model parameters to solve multiple tasks simultaneously. Nevertheless, modern powerful universal audio models~\cite{moritz20_interspeech,chu2023qwen} due to their high architectural complexity, are also unsuitable for deployment on end devices.

% Thus, the relevance of this research is determined by the need to resolve the fundamental contradiction between the growing demand for automatic recognition of metadata from audio and the stringent hardware limitations of mass-market devices.

% {\thoroughnesseng}
% Modern methods for audio metadata recognition are predominantly based on the deep learning paradigm and demonstrate high accuracy in solving isolated tasks. The standard technological pipeline includes the stage of transforming the original audio signal into a mel-spectrogram followed by processing using convolutional (CNN) or convolutional-recurrent (CRNN) neural networks. Among the most common ASR architectures are Connectionist Temporal Classification (CTC), attention-based models (Listen, Attend and Spell), transformer architectures (Conformer), and RNN-Transducer, which is particularly attractive for resource-constrained devices due to its ability to perform streaming recognition in real time. A significant trend in recent years is the development of universal architectures, such as the hybrid Conformer model~\cite{gulati20_interspeech} for speech recognition, BEATs~\cite{10.5555/3618408.3618611}, using self-supervised learning for audio event tasks, and large-scale multimodal systems like Qwen-Audio~\cite{chu2023qwen}, capable of solving a wide range of tasks within a single framework.

% However, the most advanced (State-of-the-art, SOTA) solutions are characterized by exceptionally high computational complexity, ranging from tens of millions to billions of parameters, making them inapplicable for deployment on resource-constrained devices. Parallel research is actively conducted on creating compact models~\cite{schmid2023cp}, as well as optimizing architectures for individual tasks — acoustic scene classification~\cite{schmid2022knowledge,morato2021low}, sound event detection~\cite{cerutti2020compact,shanmukha2024sound}, and biometrics~\cite{vlaj2022acoustic,tursunov2021age}. For compact solutions in the ASC task, the CP-Mobile model with 61K parameters achieves 57\% accuracy on the Audioset dataset; in SED, CRNN-based architectures with 50K to 200K parameters are common; for SCR, models with ~20-40K parameters achieve about 95\% accuracy; in biometric tasks, compact CNNs with ~30-80K parameters show ~96\% accuracy for gender and ~67\% for age classification. This research includes developing specialized and optimized neural network blocks, applying weight quantization and network pruning methods. The basic architectural patterns for creating compact models are convolutional neural networks (CNNs), which effectively extract spatio-temporal features from spectrograms, and convolutional-recurrent networks (CRNNs), combining CNNs with recurrent layers (most often Gated Recurrent Unit, GRU) for modeling temporal dependencies. Despite the progress achieved within individual tasks, these approaches remain highly specialized. Thus, an urgent problem is the development of universal neural network compression methods with broad applicability to heterogeneous audio processing tasks.

% A promising direction for building resource-efficient audio understanding systems is Multi-Task Learning (MTL)~\cite{liu2019end,ma2018modeling,misra2016cross,ruder2019latent,krause2022binaural,khandelwal23_interspeech}. This established machine learning paradigm allows a single model to solve several interrelated tasks simultaneously. A typical, so-called "flat," MTL architecture consists of a shared encoder that extracts a universal latent representation from the input data, and a set of lightweight specialized decoders, each processing the obtained encoded representation and converting it into final predictions for its specific task. This organization provides significant gains in computational efficiency through the repeated use of encoder outputs during inference. Formally, the parametric savings from using one encoder for $t$ tasks instead of $t$ independent models is estimated as $(t-1)|E|$, where $|E|$ is the number of encoder parameters, which is substantial since the encoder constitutes the main part of the model parameters. Empirical research~\cite{liang2021scene,zamir2018taskonomy,pmlr-v119-standley20a} confirms that joint training of synergistic tasks through the sharing of common features can improve the accuracy of each compared to isolated training.

% Nevertheless, the successful adaptation of the MTL paradigm for creating compact models is associated with a number of unresolved methodological problems:

% \begin{enumerate}
%     \item Task interference (competition): In conditions of limited capacity of a compact network, weakly correlated or conflicting tasks can lead to performance degradation.
%     \item Lack of a systematic methodology for determining optimal parameter sharing strategies in lightweight multi-task architectures. In particular, there is a non-trivial dependence of MTL effectiveness on the depth of shared layers: for synergistic tasks, a larger number of shared layers leads to better results, while for conflicting tasks it leads to degradation.
%     \item Suboptimality of learning algorithms: Existing methods for training multi-task models require adaptation to work under stringent resource constraints.
% \end{enumerate}

% Sparse training, based on the Lottery Ticket Hypothesis~\cite{chen2020long,franklelottery,malach2020proving}, is another powerful model optimization method. Using this method, a subset of trainable parameters in a neural network can be found whose removal does not lead to a decrease in prediction accuracy. This is achieved by iteratively removing (pruning) weights with low magnitude. This approach has proven highly effective for model compression in various fields, including natural language processing (NLP), computer vision (CV), and recommender systems, as well as in a number of individual audio processing tasks. However, its potential for creating ultra-compact multi-task models (i.e., for joint application with MTL) in audio analytics remains virtually unexplored.

% % ----------------

% {\aimeng} is to create methods for optimization and multi-task learning of neural networks to obtain compact models for recognizing metadata in audio for low-resource devices.

% To achieve the set goal, the {\taskseng} had to be solved:
% \begin{enumerate}
%     \item Analyze modern methods for recognizing metadata in audio, as well as neural network optimization algorithms for their application in low-resource devices.
%     \item Develop a compression method for the widely used GRU architecture in audio processing tasks, based on ensembling a family of compact decoders.
%     \item Develop a multi-task learning algorithm for compact neural networks.
%     \item Develop a method for constructing the architecture of a compact multi-task neural network.
%     \item Conduct experimental studies of the proposed methods and algorithms, and compare the obtained results with the best published ones.
% \end{enumerate}

% {\methodseng}
% The dissertation uses methods of machine learning, deep learning, conducting and analyzing computational experiments, digital signal processing, audio processing, methods of multi-task machine learning, and sparse machine learning methods.

% \defpositionseng
% \begin{enumerate}
%     \item A method for optimizing GRU architecture based on neural networks, characterized in that, in order to reduce the number of trainable network parameters and the number of arithmetic operations required for its application while maintaining the prediction accuracy of the model, ensembling of several ($K$) recurrent decoders with a reduced hidden state dimension by a factor of $K$ is used.
%     \item A neural network training algorithm based on multi-task learning, using the mean-teacher method, characterized in that, in order to increase the prediction accuracy of the model for each task, data from some tasks are reused to train the model to solve other tasks by applying knowledge distillation.
%     \item A method for constructing the architecture of a compact neural network based on multi-task learning, relying on the lottery ticket hypothesis, characterized in that, in order to reduce the number of active trainable parameters, as well as the number of arithmetic operations per second, the number of shared layers and trainable parameters is selected using a combination of unstructured pruning and combinatorial-optimization tuning of shared parameters.
% \end{enumerate}

% \noveltyeng
% \begin{enumerate}
%     \item For the first time for audio processing tasks, a method of structural decomposition of the most resource-intensive component of CRNN — the recurrent decoder — into an ensemble of parallel lightweight blocks with proportionally reduced state dimension is proposed. This allows achieving a predictable, controlled reduction in the number of parameters and operations (proportional to the ensemble coefficient $K$) through a fundamentally different, initially economical architecture design, minimizing accuracy loss.
%     \item An original adaptation of the semi-supervised Mean-Teacher paradigm for a cross-task distillation scenario is proposed. Unlike the standard use where teacher and student are trained on one task, in this algorithm, a teacher model stabilized on one task becomes a source of regularizing knowledge for training a student model on another task. This creates a soft mechanism for positive transfer and interference reduction without introducing additional parameters.
%     \item A two-stage method is proposed, for the first time synthesizing the principle of "lottery tickets" with the task of architectural search for MTL. At the first stage (combinatorial tuning), the method searches not just for hyperparameters but for the optimal sharing topology: the depth of fully shared layers and branching points into task-specific paths. This solves the problem of choosing a parameter sharing strategy at the system level. At the second stage (adaptive sparsification), unstructured pruning is applied to the found optimal architecture. The part of weights not critical for all tasks is identified and removed. The method not only searches for which layers to make shared (stage 1) but also how to make these shared layers maximally sparse without compromising overall accuracy (stage 2).
% \end{enumerate}

% \theorinfluenceeng.
% The work contributes to the fundamental aspects of MTL by systematically investigating and offering solutions to key problems under conditions of limited model capacity: task interference and the search for optimal parameter sharing strategies. The proposed algorithms (cross-task distillation, hierarchical sharing based on synergy) expand the methodological apparatus of the field. The work contributes to the formation of a theoretical basis for designing neural network architectures specifically optimized for the specifics of audio signals and multi-task scenarios. The proposed method of decoder ensembling and combinatorial-optimization search for topology is a contribution to the theory of neural architecture search (NAS) for the audio domain.

% \pracinfluenceeng.
% The practical significance lies in creating ready-made methodological and algorithmic solutions for implementing advanced audio understanding systems (command recognition, user identification, acoustic context analysis) in mass-market devices with limited resources — smartphones, smart speakers, wearable gadgets, and smart home components. The developed methods enable the implementation of complex scenarios of natural human-computer interaction directly on the device, ensuring low latency, preservation of data privacy, and high energy efficiency, which is a critical requirement for commercially successful products in the field of edge artificial intelligence.

% \reliabilityeng.
% The reliability of the obtained results is confirmed by the correct use of methods, justification of problem statements, and experimental studies covering the developed technologies and algorithms. The obtained results are recognized by the scientific community: published in articles and presented at conferences.

% \objecteng.
% The process of recognizing metadata from audio using deep neural networks under conditions of limited computational resources.

% \subjecteng.
% Methods and algorithms for constructing, training, and optimizing compact multi-task neural networks for audio metadata recognition.

% \complianceeng.
% According to the specialty passport 1.2.1 — "Artificial Intelligence and Machine Learning," the dissertation belongs to the research area "4. Development of methods, algorithms, and creation of artificial intelligence and machine learning systems for processing and analyzing natural language texts, for images, speech, biomedicine, and other special types of data."

% \probationeng.
% The main results of the work were reported at the following conferences:

% \begin{itemize}
%     \item The 2026 IEEE International Conference on Acoustics, Speech, and Signal Processing (ICASSP) (04.05.2026 - 08.05.2026, Barcelona, Spain)
%     \item The 38th FRUCT Conference (05.11.2025 - 07.11.2025, Helsinki, Finland, online)
%     \item The 37th FRUCT Conference (14.05.2025 - 16.05.2025, Helsinki, Finland, online)
%     \item XIV Congress of Young Scientists (07.04.2025 - 11.04.2025)
%     \item 54th Scientific and Educational-Methodological Conference of ITMO University (27.01.2025 - 31.01.2025)
%     \item 53rd Scientific and Educational-Methodological Conference of ITMO University (29.01.2024 - 02.02.2024)
% \end{itemize}

% \contributioneng.
% All work on the dissertation topic was carried out personally by the author of this dissertation without assistance from co-authors.

% \publicationseng.
% The main results on the dissertation topic are presented in 3 publications~\cite{surkov2025memory,сурков2024совместное,surkov2026one}. Of these, 3 are published in journals indexed in the Scopus citation database.















{\actualityeng} The task of automatic speech recognition (ASR) is one of the fundamental problems in audio signal processing and artificial intelligence, aiming to convert speech signals into text. Modern high-precision ASR systems achieve impressive results through the use of very large models: for instance, OpenAI's Whisper model contains about 1.5 billion parameters, Google USM family models have over 2 billion parameters and are trained on hundreds of thousands of hours of audio data covering more than 300 languages. Large multimodal systems such as Qwen-Audio also include powerful ASR components. These models require enormous computational resources: training uses clusters of hundreds and thousands of GPUs, and inference requires high-performance servers. However, there is a growing demand for deploying speech recognition systems directly on resource-constrained devices — smartphones, smart speakers, wearable gadgets, and smart home components. An important subtask is speech command recognition (SCR), which involves reliably and quickly recognizing a small fixed set of commands ("turn on the light", "turn off the music", "increase the volume"). Unlike full-scale ASR, SCR operates with a limited vocabulary, which makes the task fundamentally simpler and gives rise to the hypothesis that it can be solved directly on the device without resorting to cloud services. In the classic cloud-based voice control pipeline, the device sends the audio stream to a remote server for speech recognition; however, this approach has serious limitations: dependence on a constant Internet connection, privacy concerns, high energy consumption requirements, and data transmission delays. Furthermore, devices operate in diverse acoustic environments (quiet rooms, noisy offices, busy streets, background music), and users may have different acoustic characteristics (different age, gender, accent, voice timbre), which significantly complicates the task of universal recognition.

In this work, the task of automatic speech recognition is considered as an applied context for which metadata recognition serves as an auxiliary mechanism for adaptation and efficiency improvement. The direct development of a full-fledged ASR system is not the subject of this research and lies beyond its scope. The main focus is on methods and algorithms that allow extracting additional information about the speaker, acoustic scene, and background events from the audio signal with minimal computational cost, which can ultimately be used for adaptation and improvement of ASR system performance under resource-constrained conditions.

To overcome these limitations and improve recognition quality both on-device and in cloud systems, a promising approach is to enrich the acoustic signal with additional information about the environment and the user. Such information includes speaker biometric characteristics (gender, age), acoustic scene class (where the conversation takes place), and background events (e.g., construction noise or the sound of breaking glass). This additional information, which we refer to in this work as metadata, allows recognition models to adapt to specific conditions and improve their accuracy. Metadata recognition tasks from audio are crucial for modern intelligent systems: acoustic scene classification (ASC) aims to determine the general environmental context; sound event detection (SED) involves identifying and temporally localizing specific discrete sounds; voice activity detection (VAD) serves as an important preprocessing step for energy saving; audio biometrics (GC, AC) deals with identifying speaker characteristics. It is important to note that many of these tasks, unlike full-scale ASR, can also be solved using a limited set of classes or features, making them potentially suitable for on-device implementation. Moreover, on-device metadata recognition opens new usage scenarios: for example, smart speakers can analyze sounds in the home and recognize anomalous events — such as breaking glass, alarms, a baby crying, or other potentially dangerous incidents — which requires continuous analysis of the acoustic environment directly on the device. Despite the existence of high-precision solutions for these tasks, they are based on deep neural networks containing hundreds of millions of trainable parameters. Such models have excessive computational complexity, making their practical application on devices with stringent resource constraints problematic.

This class of devices includes mass-market consumer electronics: mobile phones, smart speakers (such as Sber Salut, Amazon Echo, Yandex Station), smartwatches, televisions, headphones, and components of smart home ecosystems. For them, requirements of energy efficiency, low power consumption, and compactness are critical, directly determining the choice of hardware components with limited clock speeds, RAM, and persistent memory capacities. These components are not designed to run large-scale neural network models. Concurrently, the growing proliferation of smart devices creates a steady market and technological demand for efficient audio data analysis systems capable of operating directly on the device (on-device). The advantages of on-device processing include minimal latency in decision-making, preservation of user data privacy, and increased device autonomy.

Currently, effective specialized models and optimization algorithms exist for solving each of these tasks individually. However, deploying a set of independent models on a single device leads to a linear increase in the total consumption of computational resources and memory, which is impractical under the mentioned constraints. A promising paradigm for solving this problem is Multi-Task Learning (MTL), which involves using shared model parameters to solve multiple tasks simultaneously. Nevertheless, modern powerful universal audio models~\cite{moritz20_interspeech,chu2023qwen} due to their high architectural complexity, are also unsuitable for deployment on end devices.

Thus, the relevance of this research is determined by the need to resolve the fundamental contradiction between the growing demand for automatic recognition of metadata from audio and the stringent hardware limitations of mass-market devices.

{\thoroughnesseng} Modern methods for audio metadata recognition are predominantly based on the deep learning paradigm and demonstrate high accuracy in solving isolated tasks. The standard technological pipeline includes the stage of transforming the original audio signal into a mel-spectrogram followed by processing using convolutional (CNN) or convolutional-recurrent (CRNN) neural networks. Among the most common ASR architectures are Connectionist Temporal Classification (CTC), attention-based models (Listen, Attend and Spell), transformer architectures (Conformer), and RNN-Transducer, which is particularly attractive for resource-constrained devices due to its ability to perform streaming recognition in real time. A significant trend in recent years is the development of universal architectures, such as the hybrid Conformer model~\cite{gulati20_interspeech} for speech recognition, BEATs~\cite{10.5555/3618408.3618611}, using self-supervised learning for audio event tasks, and large-scale multimodal systems like Qwen-Audio~\cite{chu2023qwen}, capable of solving a wide range of tasks within a single framework.

However, the most advanced (State-of-the-art, SOTA) solutions are characterized by exceptionally high computational complexity, ranging from tens of millions to billions of parameters, making them inapplicable for deployment on resource-constrained devices. Parallel research is actively conducted on creating compact models~\cite{schmid2023cp}, as well as optimizing architectures for individual tasks — acoustic scene classification~\cite{schmid2022knowledge,morato2021low}, sound event detection~\cite{cerutti2020compact,shanmukha2024sound}, and biometrics~\cite{vlaj2022acoustic,tursunov2021age}. For compact solutions in the ASC task, the CP-Mobile model with 61K parameters achieves 57\% accuracy on the Audioset dataset; in SED, CRNN-based architectures with 50K to 200K parameters are common; for SCR, models with ~20-40K parameters achieve about 95\% accuracy; in biometric tasks, compact CNNs with ~30-80K parameters show ~96\% accuracy for gender and ~67\% for age classification. This research includes developing specialized and optimized neural network blocks, applying weight quantization and network pruning methods. The basic architectural patterns for creating compact models are convolutional neural networks (CNNs), which effectively extract spatio-temporal features from spectrograms, and convolutional-recurrent networks (CRNNs), combining CNNs with recurrent layers (most often Gated Recurrent Unit, GRU) for modeling temporal dependencies. Despite the progress achieved within individual tasks, these approaches remain highly specialized. Thus, an urgent problem is the development of universal neural network compression methods with broad applicability to heterogeneous audio processing tasks.

A promising direction for building resource-efficient audio understanding systems is Multi-Task Learning (MTL)~\cite{liu2019end,ma2018modeling,misra2016cross,ruder2019latent,krause2022binaural,khandelwal23_interspeech}. This established machine learning paradigm allows a single model to solve several interrelated tasks simultaneously. A typical, so-called "flat," MTL architecture consists of a shared encoder that extracts a universal latent representation from the input data, and a set of lightweight specialized decoders, each processing the obtained encoded representation and converting it into final predictions for its specific task. This organization provides significant gains in computational efficiency through the repeated use of encoder outputs during inference. Formally, the parametric savings from using one encoder for $t$ tasks instead of $t$ independent models is estimated as $(t-1)|E|$, where $|E|$ is the number of encoder parameters, which is substantial since the encoder constitutes the main part of the model parameters. Empirical research~\cite{liang2021scene,zamir2018taskonomy,pmlr-v119-standley20a} confirms that joint training of synergistic tasks through the sharing of common features can improve the accuracy of each compared to isolated training.

Nevertheless, the successful adaptation of the MTL paradigm for creating compact models is associated with a number of unresolved methodological problems:

\begin{enumerate}
    \item Task interference (competition): In conditions of limited capacity of a compact network, weakly correlated or conflicting tasks can lead to performance degradation.
    \item Lack of a systematic methodology for determining optimal parameter sharing strategies in lightweight multi-task architectures. In particular, there is a non-trivial dependence of MTL effectiveness on the depth of shared layers: for synergistic tasks, a larger number of shared layers leads to better results, while for conflicting tasks it leads to degradation.
    \item Suboptimality of learning algorithms: Existing methods for training multi-task models require adaptation to work under stringent resource constraints.
\end{enumerate}

Sparse training, based on the Lottery Ticket Hypothesis~\cite{chen2020long,franklelottery,malach2020proving}, is another powerful model optimization method. Using this method, a subset of trainable parameters in a neural network can be found whose removal does not lead to a decrease in prediction accuracy. This is achieved by iteratively removing (pruning) weights with low magnitude. This approach has proven highly effective for model compression in various fields, including natural language processing (NLP), computer vision (CV), and recommender systems, as well as in a number of individual audio processing tasks. However, its potential for creating ultra-compact multi-task models (i.e., for joint application with MTL) in audio analytics remains virtually unexplored.

% ----------------

{\aimeng} is to create methods for optimization and multi-task learning of neural networks to obtain compact models for recognizing metadata in audio for low-resource devices.

To achieve the set goal, the {\taskseng} had to be solved:
\begin{enumerate}
    \item Analyze modern methods for recognizing metadata in audio, as well as neural network optimization algorithms for their application in low-resource devices.
    \item Develop a compression method for the widely used GRU architecture in audio processing tasks, based on ensembling a family of compact decoders.
    \item Develop a multi-task learning algorithm for compact neural networks.
    \item Develop a method for constructing the architecture of a compact multi-task neural network.
    \item Conduct experimental studies of the proposed methods and algorithms, and compare the obtained results with the best published ones.
\end{enumerate}

{\methodseng} The dissertation uses methods of machine learning, deep learning, conducting and analyzing computational experiments, digital signal processing, audio processing, methods of multi-task machine learning, and sparse machine learning methods.

\defpositionseng
\begin{enumerate}
    \item A method for optimizing GRU architecture based on neural networks, characterized in that, in order to reduce the number of trainable network parameters and the number of arithmetic operations required for its application while maintaining the prediction accuracy of the model, ensembling of several ($K$) recurrent decoders with a reduced hidden state dimension by a factor of $K$ is used.
    \item A neural network training algorithm based on multi-task learning, using the mean-teacher method, characterized in that, in order to increase the prediction accuracy of the model for each task, data from some tasks are reused to train the model to solve other tasks by applying knowledge distillation.
    \item A method for constructing the architecture of a compact neural network based on multi-task learning, relying on the lottery ticket hypothesis, characterized in that, in order to reduce the number of active trainable parameters, as well as the number of arithmetic operations per second, the number of shared layers and trainable parameters is selected using a combination of unstructured pruning and combinatorial-optimization tuning of shared parameters.
\end{enumerate}

\noveltyeng
\begin{enumerate}
    \item For the first time for audio processing tasks, a method of structural decomposition of the most resource-intensive component of CRNN — the recurrent decoder — into an ensemble of parallel lightweight blocks with proportionally reduced state dimension is proposed. This allows achieving a predictable, controlled reduction in the number of parameters and operations (proportional to the ensemble coefficient $K$) through a fundamentally different, initially economical architecture design, minimizing accuracy loss.
    \item An original adaptation of the semi-supervised Mean-Teacher paradigm for a cross-task distillation scenario is proposed. Unlike the standard use where teacher and student are trained on one task, in this algorithm, a teacher model stabilized on one task becomes a source of regularizing knowledge for training a student model on another task. This creates a soft mechanism for positive transfer and interference reduction without introducing additional parameters.
    \item A two-stage method is proposed, for the first time synthesizing the principle of "lottery tickets" with the task of architectural search for MTL. At the first stage (combinatorial tuning), the method searches not just for hyperparameters but for the optimal sharing topology: the depth of fully shared layers and branching points into task-specific paths. This solves the problem of choosing a parameter sharing strategy at the system level. At the second stage (adaptive sparsification), unstructured pruning is applied to the found optimal architecture. The part of weights not critical for all tasks is identified and removed. The method not only searches for which layers to make shared (stage 1) but also how to make these shared layers maximally sparse without compromising overall accuracy (stage 2).
\end{enumerate}

\theorinfluenceeng. The work contributes to the fundamental aspects of MTL by systematically investigating and offering solutions to key problems under conditions of limited model capacity: task interference and the search for optimal parameter sharing strategies. The proposed algorithms (cross-task distillation, hierarchical sharing based on synergy) expand the methodological apparatus of the field. The work contributes to the formation of a theoretical basis for designing neural network architectures specifically optimized for the specifics of audio signals and multi-task scenarios. The proposed method of decoder ensembling and combinatorial-optimization search for topology is a contribution to the theory of neural architecture search (NAS) for the audio domain.

\pracinfluenceeng. The practical significance lies in creating ready-made methodological and algorithmic solutions for implementing advanced audio understanding systems (command recognition, user identification, acoustic context analysis) in mass-market devices with limited resources — smartphones, smart speakers, wearable gadgets, and smart home components. The developed methods enable the implementation of complex scenarios of natural human-computer interaction directly on the device, ensuring low latency, preservation of data privacy, and high energy efficiency, which is a critical requirement for commercially successful products in the field of edge artificial intelligence.

\reliabilityeng. The reliability of the obtained results is confirmed by the correct use of methods, justification of problem statements, and experimental studies covering the developed technologies and algorithms. The obtained results are recognized by the scientific community: published in articles and presented at conferences.

\objecteng. The process of recognizing metadata from audio using deep neural networks under conditions of limited computational resources.

\subjecteng. Methods and algorithms for constructing, training, and optimizing compact multi-task neural networks for audio metadata recognition.

\complianceeng. According to the specialty passport 1.2.1 — "Artificial Intelligence and Machine Learning," the dissertation belongs to the research area "4. Development of methods, algorithms, and creation of artificial intelligence and machine learning systems for processing and analyzing natural language texts, for images, speech, biomedicine, and other special types of data."

\probationeng. The main results of the work were reported at the following conferences:

\begin{itemize}
    \item The 2026 IEEE International Conference on Acoustics, Speech, and Signal Processing (ICASSP) (04.05.2026 - 08.05.2026, Barcelona, Spain)
    \item The 38th FRUCT Conference (05.11.2025 - 07.11.2025, Helsinki, Finland, online)
    \item The 37th FRUCT Conference (14.05.2025 - 16.05.2025, Helsinki, Finland, online)
    \item XIV Congress of Young Scientists (07.04.2025 - 11.04.2025)
    \item 54th Scientific and Educational-Methodological Conference of ITMO University (27.01.2025 - 31.01.2025)
    \item 53rd Scientific and Educational-Methodological Conference of ITMO University (29.01.2024 - 02.02.2024)
\end{itemize}

\contributioneng. All work on the dissertation topic was carried out personally by the author of this dissertation without assistance from co-authors.

\publicationseng. The main results on the dissertation topic are presented in 3 publications~\cite{surkov2025memory,сурков2024совместное,surkov2026one}. Of these, 3 are published in journals indexed in the Scopus citation database.
```

## common/concl.tex

```latex
В рамках диссертационного исследования решена актуальная научно-техническая задача создания методов и алгоритмов для построения компактных нейронных сетей, способных выполнять множественные задачи анализа аудиосигналов в условиях жёстких ограничений по вычислительным ресурсам, характерных для встраиваемых и мобильных устройств.

В первой главе был проведён систематический анализ предметной области, выявлены ключевые проблемы и научные пробелы, что позволило сформулировать цель и задачи исследования. Установлена объективная потребность в методах, обеспечивающих баланс между точностью, размером модели и сложностью вычислений при решении задач извлечения аудиометаинформации из аудиосигнала (детектирование речевой активности, распознавание команд, биометрическая классификация, детектирование звуковых событий и классификация акустических сцен).

Во второй главе разработан и экспериментально обоснован новый метод сжатия рекуррентного декодера в CRNN-архитектурах для детектирования звуковых событий. Метод основан на замене единого блока GRU ансамблем параллельных GRU с меньшим скрытым размером (многоголовый декодер). Доказано, что данная декомпозиция позволяет существенно снизить параметрическую сложность декодера (с $\mathcal{O}(DH + H^2)$ до $\mathcal{O}(DH + H^2/k)$) без потери, а в ряде случаев с улучшением точности предсказаний. Наилучший результат продемонстрировала конфигурация модели $M_5(8)$, которая при 3.2M параметров достигла показателей, превосходящих базовые модели низкой сложности на 4.3\%. Метод является вкладом в направление проектирования эффективных рекуррентных компонентов для аудиоанализа.

В третьей главе предложен и исследован алгоритм последовательного многозадачного обучения с заморозкой кодировщика (FreezeMTL) для совместного решения задач детектирования звуковых событий и классификации акустических сцен. Экспериментально показано, что данный алгоритм позволяет достичь синергетического эффекта: итоговая модель размером 633.5K параметров обеспечивает сохранение высокой точности классификации акустических сцен (42.44\%, отставание 0.46\%) и одновременное улучшение точности детектирования звуковых событий на 2.56\%. Результаты главы подтвердили возможность эффективного использования одного компактного кодировщика для извлечения признаков, релевантных двум разнородным аудиозадачам.

В четвёртой главе предложен и валидирован метод построения архитектуры компактной многозадачной сети, основанный на комбинации принципов иерархического многозадачного обучения и гипотезы «лотерейного билета». Суть метода заключается в двухэтапном подходе: первоначальное задание структуры с наиболее эффективной глубиной общего кодировщика на основе анализа синергии, с последующей автоматической тонкой настройкой паттерна разделения весов с помощью неструктурированного разреженного обучения (MTL-LTH). Эксперименты подтвердили, что данный комбинированный подход обеспечивает наилучший баланс: при сохранении размера модели на уровне однозадачного аналога (около 30K параметров) достигается минимальное снижение точности (AR = $-1.3\%$). Это превосходит результаты как чисто эвристических, так и альтернативных алгоритмических стратегий поиска разреженной подсети.

Таким образом, в ходе диссертационного исследования достигнута поставленная цель – созданы методы оптимизации и многозадачного обучения для получения компактных моделей распознавания аудиометаинформации. Основные научные результаты работы заключаются в следующем:
\begin{enumerate}
    \item Создан метод структурной декомпозиции GRU-декодера для детектирования звуковых событий, обеспечивающий повышение параметрической эффективности CRNN-архитектур.
    \item Разработан и обоснован алгоритм последовательного многозадачного обучения с заморозкой кодировщика, позволяющий достичь синергии при совместном решении задач SED и ASC в компактной модели.
    \item Разработан комбинированный метод синтеза архитектуры, интегрирующий принципы контролируемого проектирования иерархии и автоматической оптимизации паттерна весов через разреженное обучение, доказавший свою эффективность для создания компактных многозадачных моделей.
\end{enumerate}

Наряду с полученными результатами, следует отметить ограничения, присущие проведённому исследованию. Предложенные методы были экспериментально валидированы на ограниченном наборе задач в рамках аудиодомена; их перенос на другие комбинации задач, типы данных или архитектурные решения требует дополнительных исследований. В частности, эффективность многозадачного обучения существенно зависит от степени синергии между задачами, и характер этой синергии может меняться для различных пар задач. Кроме того, применение неструктурированного разреженного обучения в методе MTL-LTH создаёт разреженность на уровне отдельных весов, которая не обеспечивает прямого ускорения вычислений на стандартных процессорах без специализированной аппаратной или программной поддержки разреженных операций. Использованная в работе оценка вычислительной сложности (OPS) является аппаратно-независимой теоретической мерой, а не прямым предсказанием реальной производительности на целевых устройствах. Все эксперименты проводились на GPU-кластерах, и оценка эффективности на реальных встраиваемых платформах остаётся открытым вопросом.

Предложенные в работе методы могут быть адаптированы для применения не только в аудиодомене, но и для других типов данных, где актуальна задача построения ресурсоэффективных многозадачных систем. При этом следует отметить, что перенос разработанных методов на новые предметные области и типы данных требует проведения дополнительных экспериментальных исследований, настройки гиперпараметров и адаптации архитектурных решений с учётом специфики конкретной задачи. С теоретической точки зрения основные принципы — структурная декомпозиция рекуррентных блоков, кросс-задачная дистилляция и двухэтапный синтез архитектуры на основе иерархического разделения и разреженного обучения — обладают достаточной общностью и могут быть распространены на другие модальности при соответствующей адаптации. Полученные результаты вносят вклад в развитие теорий сжатия нейронных сетей и многозадачного обучения, а также открывают перспективы для дальнейших исследований в области построения ресурсоэффективных многозадачных систем для различных типов данных и прикладных задач.
```

## common/concl_eng.tex

```latex
Within the framework of the dissertation research, the current scientific and technical problem of creating methods and algorithms for building compact neural networks capable of performing multiple audio signal analysis tasks under the stringent computational resource constraints typical for embedded and mobile devices has been solved.

In the first chapter, a systematic analysis of the subject area was conducted, key problems and scientific gaps were identified, which allowed formulating the aim and objectives of the research. An objective need for methods ensuring a balance between accuracy, model size, and computational complexity when solving tasks of extracting metadata from audio signals (voice activity detection, command recognition, biometric classification, sound event detection, and acoustic scene classification) was established.

In the second chapter, a new method for compressing the recurrent decoder in CRNN architectures for sound event detection was developed and experimentally substantiated. The method is based on replacing a single GRU block with an ensemble of parallel GRUs with a smaller hidden size (multi-head decoder). It is proven that this decomposition significantly reduces the parametric complexity of the decoder (from $\mathcal{O}(DH + H^2)$ to $\mathcal{O}(DH + H^2/k)$) without loss, and in some cases with an improvement in prediction accuracy. The best result was demonstrated by the $M_5(8)$ model configuration, which with 3.2M parameters achieved metrics surpassing basic low-complexity models by 4.3\%. The method contributes to the field of designing efficient recurrent components for audio analysis.

In the third chapter, an algorithm for sequential multi-task learning with encoder freezing (FreezeMTL) for the joint solution of sound event detection and acoustic scene classification tasks was proposed and investigated. It was experimentally shown that this algorithm allows achieving a synergistic effect: the final model with a size of 633.5K parameters ensures the preservation of high accuracy in acoustic scene classification (42.44\%, lag of 0.46\%) and simultaneously improves sound event detection accuracy by 2.56\%. The results of the chapter confirmed the possibility of effectively using a single compact encoder to extract features relevant to two heterogeneous audio tasks.

In the fourth chapter, a method for constructing the architecture of a compact multi-task network, based on a combination of the principles of hierarchical multi-task learning and the lottery ticket hypothesis, was proposed and validated. The essence of the method lies in a two-stage approach: initial setting of a framework structure with the most effective depth of the shared encoder based on synergy analysis, followed by automatic fine-tuning of the weight sharing pattern using unstructured pruning (MTL-LTH). Experiments confirmed that this combined approach provides the best balance: while maintaining the model size at the level of a single-task analogue (about 30K parameters), minimal accuracy reduction is achieved (AR = $-1.3\%$). This surpasses the results of both purely heuristic and alternative algorithmic strategies for searching for a sparse subnet.

Thus, during the dissertation research, the set aim has been achieved — methods for optimization and multi-task learning for obtaining compact models of audio metadata recognition have been created. The main scientific results of the work are as follows:
\begin{enumerate}
    \item A method for structural decomposition of the GRU-decoder for sound event detection has been created, providing increased parametric efficiency of CRNN architectures.
    \item An algorithm for sequential multi-task learning with encoder freezing has been developed and substantiated, allowing synergy to be achieved in the joint solution of SED and ASC tasks in a compact model.
    \item A combined architecture synthesis method integrating the principles of controlled hierarchy design and automatic optimization of the weight pattern through pruning has been developed, proving its effectiveness for creating compact multi-task models.
\end{enumerate}

Alongside the obtained results, the limitations inherent to the conducted research should be noted. The proposed methods were experimentally validated on a limited set of tasks within the audio domain; their transfer to other combinations of tasks, data types, or architectural solutions requires additional research. In particular, the effectiveness of multi-task learning significantly depends on the degree of synergy between tasks, and the nature of this synergy may vary for different task pairs. Furthermore, the application of unstructured pruning in the MTL-LTH method creates sparsity at the level of individual weights, which does not provide direct computational acceleration on standard processors without specialized hardware or software support for sparse operations. The computational complexity estimate used in the work (OPS) is a hardware-independent theoretical measure, rather than a direct prediction of real performance on target devices. All experiments were conducted on GPU clusters, and the evaluation of effectiveness on real embedded platforms remains an open question.

The methods proposed in the work can be adapted for application not only in the audio domain but also for other data types where the task of building resource-efficient multi-task systems is relevant. It should be noted, however, that transferring the developed methods to new subject areas and data types requires additional experimental studies, hyperparameter tuning, and adaptation of architectural solutions taking into account the specifics of the particular task. From a theoretical perspective, the main principles — structural decomposition of recurrent blocks, cross-task distillation, and two-stage architecture synthesis based on hierarchical sharing and sparse training — are sufficiently general and can be extended to other modalities with appropriate adaptation. The obtained results contribute to the development of theories of neural network compression and multi-task learning, and also open perspectives for further research in the field of building resource-efficient multi-task systems for various data types and applied tasks.
```

## Dissertation/part1.tex

```latex
\chapter{Обзор предметной области} \label{chapt1}

\section{Задача распознавания речи}
\label{into_asr}

Распознавание речи (Automatic Speech Recognition, ASR) представляет собой одну из фундаментальных задач в области обработки аудиосигналов и искусственного интеллекта. Целью ASR является преобразование речевого сигнала в текст, что позволяет обеспечить естественный интерфейс взаимодействия человека с компьютером. В настоящее время ASR активно используется в различных устройствах и сервисах: голосовое управление в смартфонах и умных часах, голосовые помощники в автомобилях, интерактивные голосовые меню в колл-центрах, системы субтитрирования на телевидении и в видеоконференциях, а также в медицинских системах автоматического заполнения карт и в системах домашней автоматизации для управления умным домом.

Современные методы распознавания речи можно разделить на несколько основных подходов. Традиционный подход включал использование скрытых марковских моделей (Hidden Markov Models, HMM)~\cite{rabiner1986introduction} в сочетании с гауссовскими смесями (Gaussian Mixture Models, GMM)~\cite{reynolds2009gaussian} для акустического моделирования и n-граммных языковых моделей. Однако с развитием глубокого обучения данная парадигма была полностью вытеснена нейросетевыми подходами. В настоящее время стандартным решением являются сквозные (end-to-end) нейронные сети, которые непосредственно отображают спектрограмму аудиосигнала в текстовую последовательность. Среди наиболее распространённых архитектур можно выделить:

\begin{itemize}
    \item \textbf{Connectionist Temporal Classification (CTC)}~\cite{graves2006connectionist} — подход, позволяющий обучать нейронные сети без предварительного выравнивания аудио- и текстовой последовательностей. Модели на основе CTC, такие как DeepSpeech, широко используются благодаря своей эффективности и простоте.
    
    \item \textbf{Модели на основе внимания (Attention-based Encoder-Decoder)} — архитектуры, в которых энкодер преобразует аудиосигнал в последовательность скрытых представлений, а декодер генерирует текст, используя механизм внимания для выбора наиболее релевантных частей аудио. Классическим примером является модель Listen, Attend and Spell (LAS)~\cite{chan2016listen}.
    
    \item \textbf{Трансформерные архитектуры} — в последние годы трансформеры, изначально разработанные для задач обработки естественного языка, были адаптированы для распознавания речи. Модели на основе трансформеров демонстрируют высокую точность благодаря способности эффективно моделировать долгосрочные зависимости в аудиосигнале. Примером является гибридная модель Conformer~\cite{gulati20_interspeech}, сочетающая свёрточные и трансформерные слои.

    \item \textbf{Модели RNN-Transducer (RNN-T)}~\cite{zhang2020transformer} — архитектура, объединяющая в себе принципы CTC и attention-based моделей. RNN-T состоит из трёх основных компонентов: энкодера, обрабатывающего аудиопоследовательность, декодера-предсказателя (prediction network), моделирующего языковые зависимости на основе уже распознанного текста, и сети объединения (joint network), которая комбинирует выходы энкодера и декодера для вычисления вероятностей следующего символа. Ключевым преимуществом RNN-T является способность выполнять потоковое распознавание речи в реальном времени, что делает эту архитектуру особенно привлекательной для низкоресурсных устройств. RNN-T широко используется в современных системах, например, в голосовом ассистенте Google и в некоторых моделях компании Apple.
\end{itemize}

\begin{figure}[h]
	\centering
	\includegraphics[width=0.8\linewidth]{images/asr_pipeline.png}
	\caption{Пайплайн распознавания речи}
	\label{fig:asr_pipeline}
\end{figure}

Независимо от выбранной архитектуры, стандартный пайплайн распознавания речи включает несколько этапов (см. Рис.~\ref{fig:asr_pipeline}). Входной аудиосигнал сначала преобразуется в последовательность признаков, чаще всего в виде мел-частотных цепстральных коэффициентов (MFCC) или логарифмических мел-спектрограмм. Затем эти признаки подаются на вход нейронной сети, которая вычисляет вероятности для каждого возможного слова или фонемы. Финальным этапом является декодирование, где с помощью языковой модели выбирается наиболее вероятная текстовая последовательность.

Для оценки качества систем распознавания речи используются следующие метрики:

\begin{itemize}
    \item \textbf{Word Error Rate (WER)} — основная метрика, вычисляемая как минимальное число операций вставки, удаления и замены, необходимых для преобразования распознанного текста в эталонный, отнесённое к общему числу слов в эталоне. Снижение WER является основной целью при разработке ASR-систем.
    
    \item \textbf{Character Error Rate (CER)} — аналогичная WER метрика, но вычисляемая на уровне символов. Используется для языков с неоднозначной сегментацией слов.
    
    \item \textbf{Word Accuracy (WAcc)} — доля правильно распознанных слов.
\end{itemize}

Важно отметить, что современные высокоточные системы распознавания речи достигают впечатляющих результатов именно за счёт использования очень больших моделей. Например, модель Whisper~\cite{pmlr-v202-radford23a} от OpenAI содержит около 1,5 миллиардов параметров. Модели семейства Google USM~\cite{zhang2023google} имеют более 2 миллиардов параметров и обучаются на сотнях тысяч часов аудиоданных, охватывающих более 300 языков. Крупные мультимодальные системы, такие как Qwen-Audio, также включают мощные ASR-компоненты. Эти модели требуют огромных вычислительных ресурсов: для обучения используются кластеры из сотен и тысяч GPU, а для инференса необходимы серверы с высокой производительностью.

Применение систем распознавания речи в реальной жизни чрезвычайно широко. Голосовые ассистенты (Салют, Siri, Google Assistant, Алиса, Маруся) используют ASR для понимания команд пользователя. Системы стенографирования и субтитрирования в реальном времени активно применяются на телевидении, в образовании и для создания доступной среды для людей с нарушениями слуха. В медицине ASR используется для автоматического заполнения медицинских карт, что существенно экономит время врачей. В автомобильной промышленности голосовое управление позволяет водителю взаимодействовать с навигационной системой и мультимедиа, не отвлекаясь от дороги. Кроме того, системы ASR являются ключевым компонентом в системах безопасности, где они могут использоваться для анализа звуковой обстановки и обнаружения аномалий.

\section{Задача распознавания речи на низкоресурсных устройствах} \label{intro_asr_on_device}

Мобильные устройства и устройства Интернета вещей (IoT) стали неотъемлемой частью повседневной жизни. К ним относятся смартфоны, планшеты, умные колонки (такие как Sber Salut, Amazon Echo, Яндекс Станция), носимые гаджеты (умные часы, наушники), телевизоры и многочисленные компоненты экосистемы «умного дома» — датчики, камеры, системы освещения и климат-контроля. 

На сегодняшний день основным способом взаимодействия человека с такими устройствами является голосовое управление. Это естественный и интуитивно понятный интерфейс, который не требует специального обучения и позволяет выполнять операции быстрее, чем через сенсорный экран или физические кнопки. Пользователи привыкли управлять умным домом голосом, задавать вопросы ассистентам, включать музыку или запрашивать информацию с помощью речи.

\begin{figure}[h]
	\centering
	\includegraphics[width=0.8\linewidth]{images/on_device_asr_pipeline.png}
	\caption{Пайплайн голосового управления устройством}
	\label{fig:on_device_asr_pipeline}
\end{figure}

В классическом пайплайне голосового управления используется подход, основанный на облачных вычислениях (см. Рис.~\ref{fig:on_device_asr_pipeline}). Устройство постоянно находится в режиме ожидания, выполняя детектирование речевой активности (Voice Activity Detection, VAD) и прослушивая специальное активационное слово (так называемый \textit{споттер}, или ключевое слово, например, «Алиса» или «Ok Google»). Как только споттер срабатывает, устройство начинает записывать аудиопоток и отправляет его на удалённый сервер для распознавания речи. На сервере работает большая ASR-модель, которая преобразует речь в текст, анализирует команду и возвращает ответ, который может быть синтезирован в речь или выполнен в виде действия (например, включение музыки или света). Такой подход, хотя и обеспечивает высокое качество распознавания, имеет серьёзные ограничения.

Главная причина использования облачного пайплайна заключается в том, что распознавание речи непосредственно на устройстве крайне ресурсозатратно. В мобильных устройствах, работающих от батареи, это критично — дополнительные вычислительные нагрузки могут сократить время автономной работы на несколько часов. Кроме того, ресурсы процессора являются общими для всех приложений, и фоновый анализ аудио может замедлять работу других важных процессов.

Однако переход на облачную архитектуру порождает собственные проблемы. Во-первых, такой подход сильно ограничивает сценарии использования устройства. Для работы ему необходимо постоянное подключение к интернету. В ситуациях, когда соединение нестабильно или отсутствует (например, в автомобиле при проезде через тоннель, в отдалённых районах или в условиях слабого сигнала), голосовое управление становится недоступным. Во-вторых, серьёзную проблему представляет конфиденциальность пользовательских данных. Отправка аудиозаписей на внешние серверы создаёт риски утечки конфиденциальной информации, что вызывает недоверие пользователей к производителям устройств.

Помимо этого, устройства сталкиваются с вариативностью условий эксплуатации. Пользователи могут иметь различные акустические характеристики — разный возраст, пол, акцент, тембр голоса и особенности произношения. Это усложняет задачу универсального распознавания речи. Кроме того, устройства работают в разнообразных акустических средах: в тихой комнате, в шумном офисе, на оживлённой улице, в присутствии фоновой музыки или работающих бытовых приборов. Внешние шумы, реверберация и эхо могут сильно искажать речевой сигнал, снижая точность распознавания. Выходом из этой ситуации может послужить обучение отдельных моделей, специализирванных на работу в конкретных условиях. Однако, под каждый из вышеописанных сценариев требуется отдельная обученная модель, а также механизм выбора подходящей нейронной сети, которая бы распознала речь в данный момент времени с наибольшей возможной точностью.

Ещё одним важным сценарием использования устройств является обеспечение безопасности. Умные колонки и системы аудиомониторинга могут анализировать звуки в доме и пытаться распознавать аномальные события — такие как звук разбитого стекла, сигнализация, плач ребёнка или другие потенциально опасные происшествия. Это требует непрерывного анализа акустической обстановки, что невозможно без эффективных on-device алгоритмов.

Таким образом, распознавание речи на низкоресурсных устройствах представляет собой критически важное и активно развивающееся направление исследований. Традиционный облачный пайплайн не подходит для многих практических сценариев, и разработчики обращаются к альтернативным подходам.

Одним из перспективных решений является распознавание дополнительной аудиометаинформации непосредственно на устройстве. Например, для управления мультимедиа или сценариями «умного дома» часто нет необходимости решать задачу распознавания речи в общем виде — достаточно распознавать ограниченный список ключевых команд («включи свет», «выключи музыку», «увеличь громкость»). Это позволяет использовать компактные нейронные сети, способные работать в реальном времени без отправки данных на сервер. Кроме того, для улучшения качества распознавания как на устройстве, так и в облачных системах широко используется подход обогащения акустического сигнала за счёт дополнительной информации об окружающей среде и пользователе. К такой информации относятся биометрические характеристики диктора (пол, возраст), классификация акустической сцены (где происходит разговор), детектирование фоновых событий (например, шум строительных работ). Эта дополнительная информация, которую в данной работе мы будем называть \textit{аудиометаинформацией} (или метаинформацией), позволяет адаптировать модели распознавания к конкретным условиям и повысить их точность.

Как именно применять эту информацию для улучшения распознавания речи, является отдельным направлением для исследований и выходит за рамки данной работы. Здесь же мы будем обсуждать фундаментальную задачу: \textbf{как получить максимальную точность распознавания аудиометаинформации из звука при использовании минимального объёма вычислительных ресурсов}. Решение этой проблемы является ключевым шагом на пути к созданию по-настоящему интеллектуальных и автономных встраиваемых систем, способных понимать не только слова, но и контекст, в котором они произносятся.







% \section{Задачи распознавания метаинформации из звука} \label{intro_tasks}

% Аудиосигнал представляет собой один из наиболее естественных и информационно насыщенных каналов взаимодействия человека с технологическими системами, что обуславливает его центральную роль в развитии человеко-машинного интерфейса (Human-Computer Interaction, HCI)~\cite{lv2022deep}. Способность автоматически извлекать структурированную семантическую информацию из звукового потока является фундаментом для широкого спектра прикладных решений. К ним относятся голосовое управление устройствами умного дома~\cite{dacer2025smart}, контекстно-зависимая персонализация медиаконтента, системы акустического мониторинга безопасности~\cite{chi2024audio}, создание доступных интерфейсов, а также реализация интеллектуальных персональных помощников, способных понимать как содержание речи~\cite{dhanjal2024comprehensive}, так и контекст окружения~\cite{schmid2022knowledge,morato2021low,krause2022binaural}.

% Современная область аудиоаналитики охватывает множество специализированных задач, различающихся по цели и типу извлекаемой метаинформации. Классификация акустической сцены (Acoustic Scene Classification, ASC)~\cite{schmid2022knowledge,morato2021low,krause2022binaural} нацелена на определение общего контекста окружающей среды, такой как «кафе», «улица с движением транспорта» или «тихое помещение». Эта задача позволяет системе адаптировать свои алгоритмы, например, усиливая шумоподавление в шумной обстановке. Более детальную информацию предоставляет детектирование звуковых событий (Sound Event Detection, SED)~\cite{khandelwal23_interspeech,shanmukha2024sound,Turpault2019_DCASE}, которое заключается в идентификации и временной локализации конкретных дискретных звуков (например, «лай собаки», «звонок будильника», «сирена») внутри непрерывного аудиопотока. SED находит применение в системах безопасности, мониторинга и анализа городской звуковой среды.

% Фундаментальной задачей, обеспечивающей прямое речевое взаимодействие, является распознавание речи (Automatic Speech Recognition, ASR)~\cite{dhanjal2024comprehensive}, преобразующее речевой сигнал в текст. Для устройств с ограниченными вычислительными ресурсами критически важна оптимизированная версия этой задачи — распознавание речевых команд (Speech Command Recognition, SCR)~\cite{ayache2021speech,mcmahan2018listening}. Её цель — надёжно и с минимальной задержкой распознать небольшой фиксированный набор команд («выключи свет», «включи музыку»), что составляет основу функциональности умных колонок и носимых устройств. Эффективность речевых интерфейсов также зависит от детектирования речевой активности (Voice Activity Detection, VAD)~\cite{sharma2022comprehensive,mihalache2022using}, задача которого — точно разделить аудиопоток на сегменты, содержащие речь, и сегменты с фоновым шумом, музыкой или тишиной. VAD служит важным этапом предобработки для экономии энергии и повышения точности последующих систем.

% Параллельно с пониманием содержания звука развивается направление аудиобиометрии, занимающееся идентификацией характеристик самого говорящего. В него входят задачи определения пола (Gender Classification, GC) и определения возрастной группы (Age Classification, AC) по голосу~\cite{sanchez2022age}. Эти задачи используются для демографического анализа, персонализации услуг, адаптации синтезированной речи и в системах родительского контроля.

\section{Задачи распознавания аудиометаинформации из звука} \label{intro_tasks}

Аудиосигнал представляет собой один из наиболее естественных и информационно насыщенных каналов взаимодействия человека с технологическими системами, что обуславливает его центральную роль в развитии человеко-машинного интерфейса (Human-Computer Interaction, HCI)~\cite{lv2022deep}. Способность автоматически извлекать структурированную семантическую информацию из звукового потока является фундаментом для широкого спектра прикладных решений. К ним относятся голосовое управление устройствами умного дома~\cite{dacer2025smart}, контекстно-зависимая персонализация медиаконтента, системы акустического мониторинга безопасности~\cite{chi2024audio}, создание доступных интерфейсов, а также реализация интеллектуальных персональных помощников, способных понимать как содержание речи~\cite{dhanjal2024comprehensive}, так и контекст окружения~\cite{schmid2022knowledge,morato2021low,krause2022binaural}.

Рассматриваемые в данной работе типы аудиометаинформации можно классифицировать по трём уровням в зависимости от типа извлекаемой информации и её роли в контексте автоматического распознавания речи. Предлагаемая таксономия представлена на Рис.~\ref{fig:taxonomy} и включает следующие категории.

\begin{figure}[h]
	\centering
	\includegraphics[width=0.95\linewidth]{images/meta_taxonomy.png}
	\caption{Таксономия задач распознавания аудиометаинформации из звука}
	\label{fig:taxonomy}
\end{figure}

\textbf{Характеризация диктора.} Данный класс задач направлен на идентификацию биометрических и демографических характеристик говорящего на основе его речевого сигнала. К этой категории относятся:

\begin{itemize}
    \item \textbf{Определение пола (Gender Classification, GC)} — бинарная классификация, позволяющая определить пол диктора.
    \item \textbf{Определение возрастной группы (Age Classification, AC)} — классификация диктора по возрастным категориям (например, до 30 лет, 30–60 лет, старше 60 лет).
\end{itemize}

Информация данного типа может быть использована для адаптации ASR-моделей к конкретному пользователю: например, модели распознавания речи, обученные на данных определённой возрастной или гендерной группы, демонстрируют более высокую точность на соответствующих категориях пользователей. Кроме того, биометрические характеристики позволяют реализовать персонализацию устройств, адаптацию синтезированной речи и системы родительского контроля. Распознавание этих признаков на устройстве исключает необходимость передачи голосовых данных в облако, что критически важно для соблюдения требований конфиденциальности.

\textbf{Контекстуальная характеризация.} Данный класс задач направлен на анализ окружающей акустической обстановки, в которой происходит речевое взаимодействие. К этой категории относятся:

\begin{itemize}
    \item \textbf{Классификация акустической сцены (Acoustic Scene Classification, ASC)} — определение общего контекста окружающей среды, такой как «кафе», «улица с движением транспорта», «тихое помещение», «офис».
    \item \textbf{Детектирование звуковых событий (Sound Event Detection, SED)} — идентификация и временная локализация конкретных дискретных звуков (например, «лай собаки», «звонок будильника», «сирена», «звук разбитого стекла») внутри непрерывного аудиопотока.
\end{itemize}

Информация о контексте позволяет адаптировать параметры ASR-системы к текущим акустическим условиям: усиливать шумоподавление в шумной обстановке, применять специфические акустические модели для определённых сцен или активировать сценарии безопасности при обнаружении критических звуковых событий. Детектирование звуковых событий на устройстве, в частности, открывает возможности для систем домашней безопасности, способных анализировать аномальные звуки (звук разбитого стекла, сигнализация, плач ребёнка) непосредственно на устройстве без постоянной передачи аудиопотока в облако.

\textbf{Характеризация речевого сигнала.} Данный класс задач направлен на анализ непосредственно речевого сигнала и его структуры, обеспечивая эффективную работу речевых интерфейсов. К этой категории относятся:

\begin{itemize}
    \item \textbf{Детектирование речевой активности (Voice Activity Detection, VAD)} — задача бинарной классификации, направленная на разделение аудиопотока на сегменты, содержащие речь, и сегменты с фоновым шумом, музыкой или тишиной.
    \item \textbf{Распознавание речевых команд (Speech Command Recognition, SCR)} — задача классификации небольшого фиксированного набора голосовых команд («включи свет», «выключи музыку», «увеличь громкость»).
\end{itemize}

Информация данного типа имеет непосредственное прикладное значение для on-device реализации. VAD позволяет существенно экономить энергию, активируя более ресурсоёмкие компоненты системы только в присутствии речевого сигнала. SCR, в свою очередь, является базовой функциональностью умных колонок, носимых устройств и систем управления умным домом; благодаря ограниченному словарю и фиксированному набору классов эта задача принципиально более проста по сравнению с полномасштабным ASR, что делает её потенциально пригодной для решения непосредственно на устройстве без обращения к облачным сервисам.

Таким образом, предлагаемая таксономия (Рис.~\ref{fig:taxonomy}) позволяет систематизировать задачи распознавания аудиометаинформации из звука по типу извлекаемых признаков и их роли в контексте построения интеллектуальных речевых интерфейсов. Успешная реализация этих функций на низкоресурсных устройствах требует создания высокоэффективных и компактных алгоритмов обработки звука, способных работать в реальном времени без обращения к облачным вычислительным ресурсам.









\section{Компактные нейронные сети для работы в условиях ограниченных ресурсов} \label{intro_low_complexity_models}

Экспансия интеллектуальных периферийных устройств, таких как смартфоны, умные колонки (например, Sber Salut, Siri, Amazon Alexa, Яндекс Станция), носимые гаджеты (умные часы, наушники с функцией шумоподавления), компоненты умного дома (датчики, камеры) и промышленные IoT-сенсоры, формирует устойчивый спрос на встроенные системы аудиоаналитики. Ключевым требованием для таких устройств является способность обрабатывать аудиоданные непосредственно на устройстве (on-device или edge computing), что обеспечивает минимальную задержку отклика, сохранение конфиденциальности пользовательских данных (исключая их передачу в облако) и повышение энергетической автономности. Каждая из рассмотренных ранее задач находит своё применение в данном контексте: SCR и VAD являются основой голосовых интерфейсов; ASC и SED обеспечивают контекстное восприятие устройством окружающей среды; GC и AC позволяют реализовать базовую персонализацию без явной идентификации пользователя.

Однако массовые устройства имеют жёсткие аппаратные ограничения, связанные с относительно невысокой тактовой частотой процессоров (сотни МГц – низкие ГГц), малым объёмом оперативной (единицы – десятки МБ) и постоянной памяти, а также строгими лимитами на энергопотребление для работы от батареи. Прямым следствием этих ограничений является требование к компактности вычислительной модели. Компактной нейронной сетью в данном исследовании считается архитектура, которая одновременно: (1) способна решать одну или несколько целевых аудиозадач с точностью, приемлемой для практического применения; (2) имеет объём памяти (число параметров), позволяющий загрузить модель в оперативную память целевого устройства; (3) обладает вычислительной сложностью (число операций в секунду, Multiply–accumulate operation
, MACs), обеспечивающей инференс в реальном времени без перегрузки центрального или специализированного (NPU) процессора. Потребляемая энергия напрямую коррелирует с последними двумя факторами.

Для каждой из базовых задач аудиоаналитики существуют специализированные компактные решения, демонстрирующие возможность работы в условиях ограничений. Так, для задачи ASC модель CP-Mobile~\cite{schmid2023cp} с 61K параметрами показывает точность (accuracy) 57\% на датасете Audioset~\cite{gemmeke2017audio}, в то время как более ранние свёрточные сети~\cite{Mesaros2018_DCASE} достигали~43\%. В задаче SED популярны архитектуры на основе CRNN (Convolutional Recurrent Neural Network), такие как решения для конкурса DCASE~\cite{Turpault2019_DCASE}, где модели с числом параметров от 50K до 200K являются стандартом для компактного трека. Для SCR типичным бенчмарком является свёрточная сеть на датасете Google Speech Commands~\cite{warden2018speech}, где модели с ~20-40K параметров достигают точности около 95\%~\cite{ayache2021speech}. В задачах биометрии (GC и AC) компактные CNN с архитектурой, аналогичной описанной в работе~\cite{sanchez2022age} (порядка 30-80K параметров), показывают точность определения пола ~96\% и возраста ~67\% на датасете Common Voice~\cite{ardila2020common}.

Базовыми архитектурными паттернами для создания компактных моделей являются:

\begin{itemize}
    \item
    Свёрточные нейронные сети (CNN)~\cite{li2021survey}: Эффективно извлекают пространственно-временные признаки из спектрограмм, имеют высокую степень параллелизма и хорошо поддаются оптимизации. Являются основой для большинства компактных классификаторов.

    \item
    Свёрточно-рекуррентные сети (CRNN): Комбинируют CNN для извлечения признаков и рекуррентные слои (чаще всего Gated Recurrent Unit, GRU) для моделирования временных зависимостей. GRU, будучи менее параметроёмкой, чем LSTM, особенно востребована в задачах, требующих учёта ограниченного временного контекста при строгом бюджетe на параметры, таких как VAD и SED.
\end{itemize}

Таким образом, проектирование компактной нейронной сети для умных устройств представляет собой задачу поиска оптимального компромисса (trade-off) между точностью предсказания, числом параметров и вычислительной сложностью в рамках заданных аппаратных ограничений.






\section{Методы построения компактных нейронных сетей} \label{intro_build_small_models}

Острая необходимость в развертывании моделей искусственного интеллекта на низкоресурсных устройствах стимулировала развитие обширного направления исследований, посвящённого оптимизации и сжатию нейронных сетей. Целью этих методов является радикальное сокращение вычислительной сложности (количества операций) и объёма памяти, требуемых для хранения и выполнения модели, при минимальной деградации её точности. Ключевые подходы можно систематизировать следующим образом.

\textbf{Квантизация (Quantization)} --- это процесс уменьшения битности представления весов и активаций модели (например, переход от 32-битных чисел с плавающей запятой к 8-битным целочисленным значениям). Это позволяет сократить объём памяти модели в 2--4 раза и ускорить вычисления за счёт использования специализированных инструкций процессора для целочисленной арифметики. Методы пост-тренировочной квантизации (Post-Training Quantization, PTQ)~\cite{jacob2018quantization} требуют минимальных вычислительных затрат, в то время как Quantization-Aware Training, (QAT)~\cite{zhang2025survey} позволяет достичь лучшей точности, компенсируя ошибки округления в процессе обучения.

\textbf{Разреженное обучение} --- стратегия удаления из сети наименее важных параметров (весов) или структурных компонентов (нейронов, фильтров, каналов). Различают \textit{неструктурированные разреженное обучение} (удаление отдельных весов), который позволяет достичь высокой степени разреженности, но требует поддержки со стороны специализированных библиотек для эффективного выполнения, и \textit{структурированное разреженное обучение} (удаление целых каналов или фильтров), который напрямую уменьшает размеры тензоров и легко ускоряется на стандартных процессорах~\cite{he2023structured,cheng2024survey}. Важным теоретическим обоснованием является гипотеза «лотерейного билета» (Lottery Ticket Hypothesis, LTH)~\cite{franklelottery}, которая утверждает, что внутри большой сети существует разреженная подсеть («выигрышный билет»), способная при обучении с нуля достичь точности исходной модели.

\textbf{Проектирование оптимизированных архитектурных блоков} --- создание с нуля слоев и модулей, заточенных под эффективное выполнение. Классическим примером являются \textit{depthwise separable свёртки}~\cite{chollet2017xception}, которые разделяют пространственную и канальную фильтрацию, что приводит к значительному сокращению числа параметров и операций по сравнению со стандартными свёртками. Подобные блоки легли в основу целых семейств эффективных архитектур, таких как MobileNet~\cite{sinha2019thin} и EfficientNet~\cite{tan2019efficientnet}.

\textbf{Нейроархитектурный поиск (Neural Architecture Search, NAS)} представляет собой автоматизированный процесс поиска оптимальной архитектуры нейронной сети для заданной задачи и ограничений (например, по количеству параметров или FLOPS)~\cite{elsken2019neural}. Несмотря на свою мощь и способность находить высокопроизводительные компактные модели (например, MnasNet~\cite{tan2019mnasnet}), классический NAS характеризуется чрезвычайно высокой вычислительной стоимостью, часто требующей тысяч GPU-часов для сходимости. Это делает его малопригодным для индивидуальных исследований и разовых задач, хотя развитие методов одношагового (one-shot) и дифференцируемого (differentiable) NAS частично смягчает эту проблему~\cite{dong2019one,wu2019fbnet}.

\textbf{Многозадачное обучение (Multi-Task Learning, MTL)}, строго говоря, не является методом сжатия в чистом виде. Однако его парадигма, предполагающая использование общего кодировщика (shared encoder) для нескольких задач с отдельными легковесными декодерами, позволяет создать единую модель, совокупный размер которой зачастую значительно меньше, чем у набора независимых специализированных моделей. Таким образом, многозадачное обучение может рассматриваться как метод повышения параметрической эффективности системы в целом~\cite{zhang2021survey}.

Несмотря на обширный арсенал методов и значительный прогресс, особенно в области оптимизации свёрточных сетей для компьютерного зрения, \textit{отдельные архитектурные компоненты остаются недостаточно исследованными с точки зрения экстремального сжатия}. В частности, это касается рекуррентных блоков, таких как \textbf{Gated Recurrent Unit (GRU)}, которые широко используются в аудиоаналитике для моделирования временных зависимостей. В то время как существуют работы по разреженному обучению и квантизации рекуррентных сетей в целом~\cite{wen2020structured,alom2018effective}, целенаправленная оптимизация компактности GRU-слоев для задач вроде детектирования речевой активности (VAD) или звуковых событий (SED) остаётся актуальной и малоизученной проблемой. Создание методов, эффективно сочетающих преимущества лёгких свёрточных и рекуррентных компонентов в единой компактной архитектуре, представляет собой перспективное направление для исследований.

Таким образом, построение компактных нейронных сетей является комплексной инженерно-научной задачей, требующей синергии нескольких методов. Наиболее эффективные решения возникают на стыке алгоритмических подходов к сжатию, знаний о предметной области (домена) и учёта специфики целевой аппаратной платформы.



\section{Методы многозадачного обучения нейронных сетей} \label{intro_mtl_methods}

Многозадачное обучение (Multi-Task Learning, MTL) представляет собой парадигму машинного обучения, при которой единая модель обучается решению нескольких взаимосвязанных задач одновременно. Основная идея заключается в том, что индуктивное смещение (inductive bias), возникающее в ходе совместного обучения, способствует получению более общих и устойчивых внутренних представлений, что в итоге может улучшить обобщающую способность модели на каждой из отдельных задач за счёт эффекта трансфера знаний (knowledge transfer).

\textbf{Классическое многозадачное обучение и его применение в крупных моделях.} Исторически MTL применялось для улучшения обобщения и повышения точности моделей, часто в контексте крупных архитектур. Типичный подход предполагает использование общего (shared) кодировщика (encoder), который извлекает универсальные признаки из входных данных, и набора независимых специализированных декодеров (task-specific heads), проецирующих эти признаки в пространство решений для каждой задачи~\cite{caruana1997multitask,ruder2017overview}. Такая архитектура успешно используется в областях компьютерного зрения~\cite{misra2016cross,kokkinos2017ubernet}, обработки естественного языка~\cite{collobert2008unified, liu-etal-2019-multi} и мультимодального обучения. Ярким современным примером являются крупные языково-аудио модели (Large Audio-Language Models), такие как Qwen-Audio~\cite{chu2023qwen}, где многозадачное обучение позволяет единой модели решать десятки разнородных задач (распознавание речи, ответы на вопросы, анализ эмоций), достигая высокой точности за счёт масштаба и синергии данных.

\textbf{Многозадачное обучение для параметрической эффективности.} Помимо повышения точности, многозадачное обучение является мощным инструментом для повышения параметрической эффективности системы. Объединение нескольких задач в рамках одной модели с общим кодировщиком позволяет избежать дублирования наиболее ресурсоёмкой части — извлечения признаков. Формально, для $t$ задач экономия параметров по сравнению с ансамблем независимых моделей составляет приблизительно $(t-1)|\theta_E|$, где $|\theta_E|$ — число параметров кодировщика. Этот аспект делает многозадачное обучение особенно привлекательным для создания компактных систем, предназначенных для низкоресурсных устройств~\cite{misra2016cross, liu2019end}.

\textbf{Алгоритмы обучения и проблема трансфера между задачами.} Существует множество стратегий многозадачного обучения моделей, нацеленных на балансировку вклада разных задач и минимизацию негативной интерференции (negative transfer). К ним относятся динамическое взвешивание лоссов~\cite{kendall2018multi}, градиентные методы~\cite{yu2020gradient}, а также архитектурные подходы, такие как механизмы кросс-сшивания (cross-stitch networks)~\cite{misra2016cross} или смеси экспертов (mixture-of-experts)~\cite{ma2018modeling}. Однако, как показывают исследования, большинство этих методов фокусируются на управлении градиентами или архитектурой, в то время как стратегическое \textit{переиспользование самих данных одной задачи для улучшения обучения другой} (например, через механизмы псевдоразметки, дистилляции или ко-обучения) остаётся малоизученным направлением.

\textbf{Иерархическое многозадачное обучение.} Для моделирования более сложных взаимосвязей между задачами, чем простое разделение на общий и специализированные компоненты, используется иерархическое многозадачное обучение. В этом подходе задачи группируются в иерархию (дерево) на основе их семантической или статистической близости. Параметры модели организуются соответственно: задачи внутри одного кластера (узла дерева) имеют больше общих слоев, в то время как между разными кластерами общих параметров меньше или нет вовсе. Это позволяет более тонко управлять трансфером, минимизируя интерференцию между далёкими задачами и максимизируя синергию между близкими~\cite{standley2020tasks, zamir2018taskonomy}. Такой подход успешно применяется в компьютерном зрении для совместного обучения связанных атрибутов объектов.

\textbf{Совместное применение многозадачного обучения и разреженного обучения: открытые вопросы.} Перспективным направлением является комбинация многозадачного обучения с методами сжатия моделей, такими как разреженное обучение. Работа LT4REC~\cite{xiao2020lt4rec} демонстрирует применение гипотезы «лотерейного билета» в многозадачном обучении для рекомендательных систем, где для каждой задачи используется своя маска разреженного обучения, применяемая во время обучения. Однако, подобные работы, как правило, \textit{применяют стандартные техники разреженного обучения к уже заданной, часто «плоской» (fully-shared) многозадачной архитектуре}. Ключевой нерешённой проблемой при таком синтезе является определение \textit{эффективной стратегии разделения (sharing strategy)} обучаемых параметров между задачами: какие слои и в каком объёме должны быть общими, а какие — уникальными для каждой задачи.

Этот вопрос напрямую связан с концепцией \textbf{синергии задач} — количественной меры того, насколько совместное обучение пары задач увеличивает (положительная синергия) или уменьшает (отрицательная синергия, интерференция) точность по сравнению с их изолированным обучением. Степень синергии эмпирически коррелирует с оптимальным количеством общих слоёв в многозадачной модели: для синергичных задач большее число общих слоёв приводит к лучшим результатам, в то время как для конфликтующих — к деградации. Как показано в ряде исследований, определение этого оптимального числа общих слоёв является нетривиальной задачей, зависящей от конкретного набора задач, их распределений данных и ёмкости модели, и требует либо эмпирического перебора, либо сложного мета-обучения~\cite{standley2020tasks, fifty2021efficiently}. Таким образом, создание метода, который не только сжимает многозадачную модель, но и \textit{автоматически определяет оптимальную архитектуру разделения параметров на основе анализа синергии задач}, представляет собой актуальную научную проблему.





\section{Постановка цели и задач диссертации} \label{intro_aim_and_tasks}

Проведённый анализ современного состояния исследований в области аудиоаналитики, сжатия нейронных сетей и многозадачного обучения выявил значительный прогресс, однако позволил также идентифицировать ряд актуальных нерешённых проблем, ограничивающих создание эффективных систем для низкоресурсных устройств.

Во-первых, несмотря на обилие методов оптимизации свёрточных сетей, \textit{целенаправленные методы сжатия рекуррентных компонентов, в частности Gated Recurrent Unit (GRU)}, остаются малоразработанными. Данный архитектурный блок критически важен для задач, требующих учёта временных зависимостей (VAD, SED), и зачастую используется «как есть», без специализированной оптимизации под строгие бюджетные ограничения по памяти и вычислениям.

Во-вторых, в области многозадачного обучения существует дефицит \textit{специализированных алгоритмов, способных стратегически переиспользовать данные одной задачи для улучшения обучения другой}. Хотя такой подход представляется естественным способом увеличения эффективности обучающей выборки и усиления трансфера знаний, он не получил систематического развития в контексте компактных многозадачных моделей.

В-третьих, процесс проектирования компактных многозадачных архитектур сопряжён с фундаментальной сложностью, обусловленной \textit{нетривиальным характером синергии между задачами}. Как показано в литературе, совместное обучение может как увеличивать, так и уменьшать точность, причём оптимальная глубина разделяемых слоёв в многозадачных моделях сильно зависит от конкретной пары задач. Существующие методы зачастую требуют эмпирического подбора архитектуры, что непрактично в условиях ограниченных вычислительных ресурсов разработки. Таким образом, отсутствуют автоматизированные методы, которые бы \textit{на основе анализа синергии задач} определяли оптимальную стратегию разделения параметров и одновременно осуществляли эффективное сжатие итоговой модели.

Синтез выявленных проблем определяет необходимость создания целостной методологии, объединяющей анализ специфики аудиозадач, передовые методы сжатия и адаптированные алгоритмы многозадачного обучения в единый фреймворк для построения ультракомпактных и точных систем аудиопонимания.

\textbf{Целью} данной работы является создание методов оптимизации и многозадачного обучения нейронных сетей для получения компактных моделей распознавания аудиометаинформации из звука для низкоресурсных устройств.

Для достижения поставленной цели необходимо было решить следующие задачи:

\begin{enumerate}
    \item \textbf{Проанализировать современные методы распознавания аудиометаинформации из звука, а также алгоритмы оптимизации нейронных сетей для их применения в низкоресурсных устройствах.}
    \justifying{Данная задача обусловлена необходимостью формирования исчерпывающего представления о предметной области, выявления ключевых бенчмарков, установления границ известного и точного определения «белых пятен», на устранение которых направлено исследование. Её решение закладывает теоретический фундамент для последующей разработки.}

    \item \textbf{Разработать метод сжатия повсеместно используемой в задачах обработки звука архитектуры CRNN на основе ансамблирования семейства компактных декодеров.}
    \justifying{Задача направлена на преодоление первого выявленного пробела: отсутствия специализированных методов оптимизации рекуррентных компонентов. Предлагаемый подход должен обеспечить снижение сложности GRU-блоков при сохранении их способности моделировать временные зависимости.}

    \item \textbf{Разработать алгоритм многозадачного обучения для компактных нейронных сетей.}
    \justifying{Актуальность задачи проистекает из второго выявленного пробела — дефицита алгоритмов, организующих эффективный обмен знаниями между задачами в условиях ограниченной ёмкости модели. Алгоритм должен обеспечивать позитивный трансфер и минимизировать интерференцию, потенциально используя данные одних задач для регуляризации обучения другим.}

    \item \textbf{Разработать метод построения архитектуры компактной многозадачной нейронной сети.}
    \justifying{Задача является центральной для решения третьей фундаментальной проблемы — автоматизации проектирования многозадачных архитектур. Методы должны на основе количественной оценки синергии задач определять оптимальную иерархию разделяемых и специализированных параметров, а также интегрироваться с техниками сжатия (например, на основе гипотезы «лотерейного билета») для достижения целевых показателей компактности.}

    \item \textbf{Выполнить экспериментальные исследования предложенных методов и алгоритмов, а также сравнить полученные результаты с наилучшими опубликованными.}
    \justifying{Задача обеспечивает валидацию разработанных методов. Эксперименты должны подтвердить их эффективность, продемонстрировать преимущества перед существующими аналогами по критериям «точность–размер–сложность» и доказать практическую применимость для решения реальных задач аудиоаналитики на имитации целевой платформы.}
\end{enumerate}





\section*{Выводы по главе~\ref{chapt1}}
\addcontentsline{toc}{section}{\protect\numberline{}Выводы по главе~\ref{chapt1}}

В первой главе проведён анализ предметной области, охватывающий задачу распознавания речи, её применение на низкоресурсных устройствах, ключевые задачи извлечения аудиометаинформации из аудиосигнала, методы построения компактных нейронных сетей, а также современные подходы к многозадачному обучению. Проведённый анализ позволил сформулировать цель и задачи диссертационного исследования.

В разделе 1.1 рассмотрена фундаментальная задача распознавания речи (ASR). Показано, что современные высокоточные системы ASR достигают впечатляющих результатов за счёт использования архитектур с миллиардами параметров (Whisper, Google USM, Qwen-Audio), обученных на сотнях тысяч часов аудиоданных. Такие модели требуют огромных вычислительных ресурсов как для обучения, так и для инференса, что делает их непригодными для развёртывания на низкоресурсных устройствах. Рассмотрены ключевые архитектурные подходы: CTC, attention-based модели, трансформерные архитектуры (Conformer) и RNN-Transducer, а также стандартные метрики оценки качества (WER, CER, WAcc).

В разделе 1.2 проанализирована задача распознавания речи непосредственно на низкоресурсных устройствах. Показано, что классический облачный пайплайн голосового управления (споттер → отправка аудио на сервер → ASR → выполнение команды) имеет фундаментальные ограничения: зависимость от постоянного интернет-соединения, проблемы конфиденциальности пользовательских данных, а также высокие требования к энергопотреблению и вычислительным ресурсам на устройстве. Обоснована необходимость разработки on-device решений, способных работать в условиях вариативности акустической среды (шум, реверберация) и индивидуальных особенностей пользователей (акцент, пол, возраст). Сформулирована ключевая задача работы: распознавание аудиометаинформации из звука (биометрия, акустическая сцена, звуковые события) с минимальными вычислительными затратами.

В разделе 1.3 выполнен анализ ключевых задач распознавания метаинформации из звука: классификация акустической сцены (ASC), детектирование звуковых событий (SED), распознавание речевых команд (SCR), детектирование речевой активности (VAD) и аудиобиометрия (GC, AC). Установлено, что эти задачи образуют технологический фундамент современных систем человеко-машинного взаимодействия. Успешная реализация этих функций на низкоресурсных устройствах требует создания высокоэффективных и компактных алгоритмов обработки звука.

В разделе 1.4 обоснована необходимость разработки компактных нейронных сетей, обусловленная широким распространением низкоресурсных интеллектуальных устройств. Сформулировано определение компактной нейронной сети как модели, удовлетворяющей заданным аппаратным ограничениям по объёму памяти, вычислительной сложности (MACs) и энергопотреблению при сохранении приемлемой точности. Проведён обзор существующих компактных решений для каждой из базовых задач аудиоаналитики. Выделены базовые архитектурные паттерны (CNN и CRNN с GRU). Сделан вывод, что проектирование эффективных моделей для умных устройств является задачей оптимизации компромисса «точность–сложность».

В разделе 1.5 выполнен анализ современных методов построения компактных нейронных сетей. Систематизированы ключевые подходы: квантизация весов и активаций; разреженное обучение, включая теоретическую основу в виде гипотезы «лотерейного билета» (LTH); проектирование специализированных архитектурных блоков (depthwise separable свёртки); автоматизированный нейроархитектурный поиск (NAS); а также многозадачное обучение (MTL) как способ повышения параметрической эффективности. Отмечено, что, несмотря на значительный прогресс в области оптимизации свёрточных сетей, методы целенаправленной оптимизации рекуррентных компонентов, в частности Gated Recurrent Unit (GRU), остаются малоразработанными, что актуально для ключевых аудиозадач (VAD, SED). Сделан вывод о комплексном характере задачи построения компактных моделей.

В разделе 1.6 проанализирована парадигма многозадачного обучения (MTL). Рассмотрены два основных направления применения многозадачного обучения: повышение точности моделей за счёт синергии задач в крупных архитектурах и повышение параметрической эффективности систем для низкоресурсных устройств. Проанализированы алгоритмы обучения MTL-моделей, направленные на балансировку задач и минимизацию негативной интерференции. Рассмотрено иерархическое многозадачное обучение (HMTL) для моделирования сложных взаимосвязей между задачами. Выявлены два ключевых пробела в области: (1) отсутствие алгоритмов многозадачного обучения, стратегически переиспользующих данные между задачами для усиления трансфера знаний в компактных моделях; (2) сложность автоматизации проектирования многозадачных архитектур, обусловленная нетривиальной зависимостью их эффективности от синергии между конкретными задачами и выбора эффективной глубины разделяемых слоёв. Отмечено, что совместное применение многозадачного обучения и методов сжатия (например, гипотезы «лотерейного билета») остаётся малоисследованным, особенно в аудиодомене.

В разделе 1.7 на основе синтеза выявленных проблем сформулирована цель работы — создание методов оптимизации и многозадачного обучения для получения компактных моделей распознавания аудиометаинформации. Для её достижения поставлен комплекс взаимосвязанных задач, направленных на: анализ области, разработку метода сжатия CRNN/GRU на основе ансамблирования компактных декодеров, создание новых алгоритмов многозадачного обучения с переиспользованием данных, разработку методов автоматизированного построения архитектур на основе комбинации иерархического многозадачного обучения и гипотезы «лотерейного билета», а также их экспериментальную валидацию.

Таким образом, глава устанавливает теоретический фундамент и обосновывает научную новизну и актуальность планируемых исследований, определяя пути преодоления существующих ограничений в области построения эффективных систем он-девайс аудиоаналитики.

% \section*{Выводы по главе 1} \label{intro_conclusions}
% \addcontentsline{toc}{section}{\protect\numberline{}Выводы по главе 1}

% В первой главе проведён систематический анализ предметной области, что позволило сформулировать цель и задачи диссертационного исследования.

% Установлено, что извлечение метаинформации из аудиосигнала (распознавание команд, биометрия, анализ акустических сцен и событий) является технологическим ядром для современных систем человеко-машинного взаимодействия (HCI). Однако развёртывание таких систем на массовых умных устройствах наталкивается на жёсткие аппаратные ограничения по памяти, вычислительной мощности и энергопотреблению, что порождает потребность в создании ультракомпактных нейросетевых моделей.

% Проведён обзор основных направлений сжатия нейронных сетей (квантизация, прунинг, NAS, проектирование эффективных блоков). Выявлено, что, несмотря на значительный прогресс, методы целенаправленной оптимизации рекуррентных компонентов, в частности Gated Recurrent Unit (GRU), остаются малоразработанными, что актуально для ключевых аудиозадач, таких как детектирование речевой активности (VAD) и звуковых событий (SED).

% Проанализирована парадигма многозадачного обучения (MTL). Показано, что она может служить не только для повышения точности крупных моделей, но и как эффективный инструмент повышения параметрической эффективности для ресурсно-ограниченных систем. Обнаружены два ключевых пробела в области:
% \begin{itemize}
%     \item 
%     Отсутствие алгоритмов MTL, стратегически переиспользующих данные между задачами для усиления трансфера знаний в компактных моделях.

%     \item
%     Сложность автоматизации проектирования MTL-архитектур, обусловленная нетривиальной зависимостью их эффективности от синергии между конкретными задачами и выбора оптимальной глубины разделяемых слоёв.
% \end{itemize}

% На основе синтеза выявленных проблем сформулирована \textbf{цель работы} — создание методов оптимизации и многозадачного обучения для получения компактных моделей распознавания аудиометаинформации. Для её достижения поставлен комплекс взаимосвязанных задач, направленных на: анализ области, разработку метода сжатия CRNN/GRU, создание новых алгоритмов MTL, разработку методов автоматизированного построения архитектур на основе анализа синергии и их экспериментальную валидацию.

% Таким образом, глава устанавливает теоретический фундамент и обосновывает научную новизну и актуальность планируемых исследований, определяя пути преодоления существующих ограничений в области построения эффективных систем он-девайс аудиоаналитики.





% \section{Форматирование текста} \label{sect1_1}

% Мы можем сделать \textbf{жирный текст} и \textit{курсив}.

% %\newpage
% %============================================================================================================================

% \section{Ссылки} \label{sect1_2}
% Сошлёмся на библиографию. Одна ссылка: \cite[с.~54]{Sokolov}\cite[с.~36]{Gaidaenko}. Две ссылки: \cite{Sokolov,Gaidaenko}. Много ссылок:  \cite[с.~54]{Lermontov,Management,Borozda} \cite{Lermontov,Management,Borozda,Marketing,Constitution,FamilyCode,Gost.7.0.53,Razumovski,Lagkueva,Pokrovski,Sirotko,Lukina,Methodology,Encyclopedia,Nasirova,Berestova,Kriger}. И ещё немного ссылок: \cite{Article,Book,Booklet,Conference,Inbook,Incollection,Manual,Mastersthesis,Misc,Phdthesis,Proceedings,Techreport,Unpublished}. \cite{medvedev2006jelektronnye, CEAT:CEAT581, doi:10.1080/01932691.2010.513279,Gosele1999161,Li2007StressAnalysis, Shoji199895,test:eisner-sample,AB_patent_Pomerantz_1968,iofis_patent1960}

% %Попытка реализовать несколько ссылок на конкретные страницы для стандартной реализации:[\citenum{Sokolov}, с.~54; \citenum{Gaidaenko}, с.~36].

% %Несколько источников мультицитата \cites[vii--x, 5, 7]{Sokolov}[v--x, 25, 526]{Gaidaenko} поехали дальше

% Ссылки на собственные работы:~\cite{vakbib1, confbib1}

% Сошлёмся на приложения: Приложение \ref{AppendixA}, Приложение \ref{AppendixB2}.

% Сошлёмся на формулу: формула \eqref{eq:equation1}.

% Сошлёмся на изображение: рисунок \ref{img:knuth}.

% %\newpage
% %============================================================================================================================

% \section{Формулы} \label{sect1_3}

% Благодаря пакету \textit{icomma}, \LaTeX~одинаково хорошо воспринимает в качестве десятичного разделителя и запятую ($3,1415$), и точку ($3.1415$).

% \subsection{Ненумерованные одиночные формулы} \label{subsect1_3_1}

% Вот так может выглядеть формула, которую необходимо вставить в строку по тексту: $x \approx \sin x$ при $x \to 0$.

% А вот так выглядит ненумерованая отдельностоящая формула c подстрочными и надстрочными индексами:
% \[
% (x_1+x_2)^2 = x_1^2 + 2 x_1 x_2 + x_2^2
% \]

% При использовании дробей формулы могут получаться очень высокие:
% \[
%   \frac{1}{\sqrt(2)+
%   \displaystyle\frac{1}{\sqrt{2}+
%   \displaystyle\frac{1}{\sqrt{2}+\cdots}}}
% \]

% В формулах можно использовать греческие буквы:
% \[
% \alpha\beta\gamma\delta\epsilon\varepsilon\zeta\eta\theta\vartheta\iota\kappa\lambda\\mu\nu\xi\pi\varpi\rho\varrho\sigma\varsigma\tau\upsilon\phi\varphi\chi\psi\omega\Gamma\Delta\Theta\Lambda\Xi\Pi\Sigma\Upsilon\Phi\Psi\Omega
% \]

% %\newpage
% %============================================================================================================================

% \subsection{Ненумерованные многострочные формулы} \label{subsect1_3_2}

% Вот так можно написать две формулы, не нумеруя их, чтобы знаки равно были строго друг под другом:
% \begin{align}
%   f_W & =  \min \left( 1, \max \left( 0, \frac{W_{soil} / W_{max}}{W_{crit}} \right)  \right), \nonumber \\
%   f_T & =  \min \left( 1, \max \left( 0, \frac{T_s / T_{melt}}{T_{crit}} \right)  \right), \nonumber
% \end{align}

% Выровнять систему ещё и по переменной $ x $ можно, используя окружение \verb|alignedat| из пакета \verb|amsmath|. Вот так: 
% \[
%     |x| = \left\{
%     \begin{alignedat}{2}
%         &&x, \quad &\text{eсли } x\geqslant 0 \\
%         &-&x, \quad & \text{eсли } x<0
%     \end{alignedat}
%     \right.
% \]
% Здесь первый амперсанд  означает выравнивание по~левому краю, второй "--- по~$ x $, а~третий "--- по~слову <<если>>. Команда \verb|\quad| делает большой горизонтальный пробел. 

% Ещё вариант:
% \[
%     |x|=
%     \begin{cases}
%     \phantom{-}x, \text{если } x \geqslant 0 \\
%     -x, \text{если } x<0
%     \end{cases}
% \]

% Можно использовать разные математические алфавиты:
% \begin{align}
% \mathcal{ABCDEFGHIJKLMNOPQRSTUVWXYZ} \nonumber \\
% \mathfrak{ABCDEFGHIJKLMNOPQRSTUVWXYZ} \nonumber \\
% \mathbb{ABCDEFGHIJKLMNOPQRSTUVWXYZ} \nonumber
% \end{align}

% Посмотрим на систему уравнений на примере аттрактора Лоренца:

% \[ 
% \left\{
%   \begin{array}{rl}
%     \dot x = & \sigma (y-x) \\
%     \dot y = & x (r - z) - y \\
%     \dot z = & xy - bz
%   \end{array}
% \right.
% \]

% А для вёрстки матриц удобно использовать многоточия:
% \[ 
% \left(
%   \begin{array}{ccc}
%   	a_{11} & \ldots & a_{1n} \\
%   	\vdots & \ddots & \vdots \\
%   	a_{n1} & \ldots & a_{nn} \\
%   \end{array}
% \right)
% \]


% %\newpage
% %============================================================================================================================
% \subsection{Нумерованные формулы} \label{subsect1_3_3}

% А вот так пишется нумерованая формула:
% \begin{equation}
%   \label{eq:equation1}
%   e = \lim_{n \to \infty} \left( 1+\frac{1}{n} \right) ^n
% \end{equation}

% Нумерованых формул может быть несколько:
% \begin{equation}
%   \label{eq:equation2}
%   \lim_{n \to \infty} \sum_{k=1}^n \frac{1}{k^2} = \frac{\pi^2}{6}
% \end{equation}

% Впоследствии на формулы (\ref{eq:equation1}) и (\ref{eq:equation2}) можно ссылаться.

% Сделать так, чтобы номер формулы стоял напротив средней строки, можно, используя окружение \verb|multlined| (пакет \verb|mathtools|) вместо \verb|multline| внутри окружения \verb|equation|. Вот так:
% \begin{equation} % \tag{S} % tag - вписывает свой текст 
%   \label{eq:equation3}
%     \begin{multlined}
%         1+ 2+3+4+5+6+7+\dots + \\ 
%         + 50+51+52+53+54+55+56+57 + \dots + \\ 
%         + 96+97+98+99+100=5050 
%     \end{multlined}
% \end{equation}

% Используя команду \verb|\labelcref| из пакета \verb|cleveref|, можно
% красиво ссылаться сразу на несколько формул
% (\labelcref{eq:equation1,eq:equation3,eq:equation2}), даже перепутав
% порядок ссылок \verb|(\labelcref{eq:equation1,eq:equation3,eq:equation2})|.

```

## Dissertation/part2.tex

```latex

\chapter{Метод сжатия архитектуры CRNN на основе ансамблирования семейства компактных декодеров.} \label{chapt2}

\section{Классические методы детекции звуковых событий} \label{sec:classic_sed}

Задача автоматического распознавания аудиометаинформации звука заключается в идентификации и извлечении различных типов информации из аудиосигнала. Это включает такие данные, как речь~\cite{malik2021automatic}, необычные звуки или аномалии~\cite{mnasri2022anomalous}, эмоции~\cite{fahad2021survey}, аудиособытия~\cite{chan2020comprehensive}, акустические сцены~\cite{ding2024acoustic} и другие элементы, присутствующие в звуке. В современном мире автоматическая обработка аудио является важной составляющей многих приложений. Например, интеллектуальные устройства с расширенными возможностями аудиоанализа становятся все более популярными. В то же время исследователи активно изучают способы улучшения распознавания различных типов аудиоданных, что отражено в работах, представленных на ежегодной конференции по обнаружению и классификации акустических сцен и событий (DCASE)~\cite{Schmid2023,Harada_EUSIPCO2023_01,Politis2022starss22,Turpault2019_DCASE,pellegrini2023adapting,Lee_NeurIPS2024_01,Kong2020PANNs,lass,damiano_can_2024}. Ключевым направлением данного исследования является задача обнаружения звуковых событий (Sound Event Detection, SED), целью которой является идентификация специфических звуковых событий в аудиозаписи с указанием их меток, а также временных меток начала и окончания.

Современный подход к решению задачи SED предполагает преобразование входного аудиосигнала в логарифмическую мел-спектрограмму, её обработку с помощью ансамбля крупных моделей на основе трансформеров, таких как PaSST~\cite{koutini2022efficient}, BEATs~\cite{chen2023beats} и ATST~\cite{li2022atst}, с последующим декодированием полученных векторных представлений с использованием рекуррентной нейронной сети (RNN). Наиболее точное решение для задачи DCASE Task 4 достигает показателя полифонического обнаружения звука (PSDS), равного $0.68$, и использует $1$ миллиард обучаемых параметров~\cite{Schmid2024}. Следовательно, описанная система непригодна для развёртывания на интеллектуальных устройствах из-за высокой вычислительной сложности и значительных требований к ресурсам.

Альтернативный метод решения задачи SED заключается в замене большого трансформер-энкодера на память-эффективную свёрточную нейронную сеть (CNN) в сочетании с векторными представлениями, извлечёнными из замороженного трансформера BEATs~\cite{xiaofmsg}. Однако данную систему нельзя считать моделью низкой сложности из-за вычислительных затрат и требований к памяти, связанных с моделью BEATs. Более того, при анализе системы без включения BEATs становится очевидно, что основная часть обучаемых параметров сосредоточена в RNN-декодере. Ключевой задачей является сокращение количества обучаемых параметров в RNN-декодере.

\begin{figure}[h]
	\centering
	\includegraphics[width=0.5\linewidth]{images/gru.png}
	\caption{Архитектура рекуррентного блока Gated Recurrent Unit (GRU)}
	\label{fig:gru}
\end{figure}

Одним из наиболее эффективных RNN-декодеров является рекуррентный блок Gated Recurrent Unit (GRU)~\cite{zohrer2016gated}. Модель функционирует, поддерживая скрытое состояние $h_{t-1}$ и обновляя его для генерации следующего состояния $h_t$ на основе входного вектора $x_t$. Процесс обновления управляется серией механизмов вентилей, как показано на Рис.~\ref{fig:gru} и математически определено в уравнениях~\ref{eq:gru1}-\ref{eq:gru4}.

\begin{equation}
	r_t=\sigma(W_{ir}x_t+b_{ir}+W_{hr}h_{(t-1)}+b_{hr})
	\label{eq:gru1}
\end{equation}
\begin{equation}
	z_t = \sigma(W_{iz}x_t+b_{iz}+W_{hz}h_{(t-1)}+b_{hz})
	\label{eq:gru2}
\end{equation}
\begin{equation}
	\tilde{h}_t = \tanh\left(W_{i\tilde{h}}x_t+b_{i\tilde{h}}+r_t\odot(W_{h\tilde{h}}h_{(t-1)}+b_{h\tilde{h}})\right)
	\label{eq:gru3}
\end{equation}
\begin{equation}
	h_t = (1 - z_t)\odot \tilde{h}_t + z_t\odot h_{(t-1)}
	\label{eq:gru4}
\end{equation}
где $h_t$ --- скрытое состояние в момент времени $t$, $x_t$ --- входной вектор в момент времени $t$, $h_{(t-1)}$ --- скрытое состояние слоя в момент времени $(t-1)$ или начальное скрытое состояние в момент $0$, а $r_t,z_t,\tilde{h}_t$ --- вентили сброса, обновления и нового состояния соответственно. $\sigma$ обозначает сигмоидную функцию, а $\odot$ --- поэлементное произведение (произведение Адамара).

Пусть $D$ обозначает размерность входного вектора $x_t$, а $H$ --- размерность скрытого состояния. При таких условиях GRU содержит $\mathcal{O}(HD + H^2)$ обучаемых параметров.

В математических терминах система предсказания соответствует операции $Y = D_{\theta_D}(E_{\theta_E}(X))$, где $E$ обозначает энкодер, $D$ --- декодер, $\theta_E$ представляет собой множество обучаемых параметров модели энкодера, $\theta_D$ --- множество весов модели декодера, $X = (x_1, \ldots, x_N)$ --- последовательность векторов признаков логарифмической мел-спектрограммы, где $x_i \in \mathbf{R}^{D}$, а $N$ --- общее количество временных кадров. Обозначим $E_{\theta_E}(X) = Q = (q_1, \ldots, q_M)$ как последовательность векторных представлений, полученных моделью энкодера. Наконец, $Y = D_{\theta_D}(Q)$ --- выход сети. При таких обозначениях сложность модели можно определить как количество обучаемых параметров $|\theta_E| + |\theta_D|$.

Задача SED заключается в определении временных меток, соответствующих появлению каждого предопределённого звукового события. В данной работе используется набор из $10$ звуковых событий из DCASE 2024 Task 4~\cite{Turpault2019_DCASE}: звонок будильника, блендер, кот, посуда, собака, электробритва или электрическая зубная щётка, жарка, бегущая вода, речь и пылесос. Существенной проблемой в данной задаче является наличие перекрывающихся временных сегментов, связанных с различными типами событий. Для решения этой проблемы большинство современных моделей генерируют выходные данные в форме $Y \in \mathbf{R}^{N \times 10}$, где $Y_{t,c}$ представляет вероятность существования звукового события $c \in \{1, \ldots, 10\}$ во временном кадре $t \in \{1, \ldots, N\}$.

Одним из наиболее эффективных подходов к решению задачи SED является дообучение ансамбля крупных моделей-трансформеров, таких как PaSST~\cite{koutini2022efficient}, BEATs~\cite{chen2023beats} и ATST~\cite{li2022atst}, с использованием стандартной функции потерь бинарной кросс-энтропии (BCE). Конвейер предсказания дополнительно улучшается за счёт применения медианной фильтрации к выходам, что повышает метрику PSDS~\cite{mesaros2016metrics}, широко используемую для оценки SED. Альтернативный подход предполагает использование CNN низкой сложности для генерации векторных представлений, конкатенацию этих представлений с векторами признаков, полученными от вспомогательной предобученной модели BEATs, и декодирование предсказаний с помощью рекуррентной нейронной сети (RNN).

Тем не менее, вышеупомянутые подходы связаны с использованием крупных нейронных сетей, что не позволяет отнести их к моделям низкой сложности. При этом существует ряд систем, которые могут быть классифицированы как модели низкой сложности~\cite{He2022,Kim2022b}. Эти системы демонстрировали конкурентоспособную производительность до 2023 года, когда авторы DCASE Task 4 ввели возможность использования крупных нейронных сетей в качестве вспомогательных моделей для повышения общей точности предсказаний, пренебрегая их размером. Классические подходы низкой сложности принципиально схожи с ресурсоёмкими моделями, с той ключевой разницей, что они включают в себя крупный предобученный энкодер в качестве дополнительного источника генерации полезных и информативных векторных представлений из аудиозаписей. В результате большинство компактных моделей состоят из CNN-энкодера и RNN-декодера без каких-либо дополнительных крупных подсистем. В данной работе такие подходы рассматриваются в качестве базовых моделей.
















\section{Метод сжатия архитектуры CRNN на основе ансамблирования семейства компактных декодеров} \label{sec:compress_gru}

Рассмотрим сложность GRU-декодера. Модель включает три линейных слоя с $\mathcal{O}(HD)$ параметрами и три линейных слоя с $\mathcal{O}(H^2)$ весами. Оптимизируя использование этих линейных слоёв, можно уменьшить общую сложность модели. Концептуальная основа работы вдохновлена следующими методами глубокого обучения.

\begin{figure}[t]
	\centering
    \begin{subfigure}{0.49\linewidth}
        \centering
        \includegraphics[width=0.49\linewidth]{lora.drawio.png}
        \caption{Стандартный линейный слой}
    \end{subfigure}
    \begin{subfigure}{0.49\linewidth}
        \centering
        \includegraphics[width=0.49\linewidth]{lora2.drawio.png}
        \caption{LoRa}
    \end{subfigure}
	\caption{Архитектура модуля низкоранговой адаптации}
	\label{fig:lora}
\end{figure}

Первый метод называется низкоранговой адаптацией (Low-Rank Adaptation, LoRa)~\cite{hulora}. Изначально этот метод был разработан для эффективного дообучения больших языковых моделей (Large Language Models, LLMs). Основная идея LoRa основана на наблюдении, что большинство линейных слоёв в LLM обладают свойством низкого ранга. Следовательно, такие слои, которые обычно состоят из $H \times W$ весов, можно заменить двумя линейными слоями размерностей $H \times k$ и $k \times W$, разделёнными функцией активации. Рис.~\ref{fig:lora} демонстрирует схему описанной модели. Такой подход сокращает количество параметров в слое с $HW$ до $(H + W)k$. Примечательно, что было показано, что эта техника сохраняет точность предсказаний модели.

Второй метод предполагает использование серии независимых моделей предсказания и агрегацию их выходов для получения конечного результата. Такой набор моделей называется ансамблем. Данная техника продемонстрировала результаты на уровне современных достижений в различных областях, включая компьютерное зрение (Computer Vision, CV)~\cite{casado2020ensemble}, обработку естественного языка (Natural Language Processing, NLP)~\cite{anand2023deep} и автоматическое распознавание речи (Automatic Speech Recognition, ASR)~\cite{deng2014ensemble}.

\begin{figure}[t]
	\centering
	\includegraphics[width=0.5\linewidth]{images/mha.png}
	\caption{Архитектура механизма многоголового самовнимания, взятая из~\cite{vaswani2017attention}}
	\label{fig:mha}
\end{figure}

Третий подход известен как механизм многоголового самовнимания (Multi-Head Self-Attention, MHSA)~\cite{vaswani2017attention}. Стандартное самовнимание вычисляет оценки отношений между каждой парой входных векторов и генерирует выходные векторные представления на основе относительной важности каждого входного вектора. Для этого модуль самовнимания проецирует входные векторы в единое векторное пространство размерности $H$, в котором выполняются эти операции. В отличие от этого, многоголовое самовнимание проецирует входные векторы в $k$ независимых векторных пространств, каждое размерностью $H/k$, как показано на Рис.~\ref{fig:mha}. Затем оно выполняет упомянутые операции внутри каждого подпространства и конкатенирует результаты, получая итоговую последовательность векторов размерностью $k \cdot (H/k) = H$. Многоголовое внимание позволяет модели одновременно обрабатывать информацию из различных подпространств представлений на разных позициях. Эта способность ограничена в случае одноголового внимания.

\begin{figure}[t]
	\centering
    \begin{subfigure}[t]{0.49\linewidth}
        \centering
        \includegraphics[width=0.49\linewidth]{mhgru.drawio.png}
        \caption{Стандартный GRU}
    \end{subfigure}
    \begin{subfigure}[t]{0.49\linewidth}
        \centering
        \includegraphics[width=0.49\linewidth]{mhgru2.drawio.png}
        \caption{Многоголовый GRU}
    \end{subfigure}
	\caption{Архитектура предлагаемого многоголового GRU-декодера}
	\label{fig:mh_gru}
\end{figure}

Основываясь на этих идеях, предлагается новая многоголовая рекуррентная нейронная сеть в качестве модели декодера для решения задачи SED. Рис.~\ref{fig:mh_gru} иллюстрирует схематическую архитектуру предложенного подхода. В частности, мы заменяем стандартный GRU со скрытым размером $H$ на ансамбль из $k$ меньших GRU, каждый со скрытым размером $H/k$. Мы называем эти GRU «головами», а всю модель --- многоголовым GRU. В то время как исходный GRU генерирует выходной вектор размерности $H$, предлагаемый нами ансамбль производит серию векторов, каждый размерностью $H/k$. Эти векторы конкатенируются в единый вектор размерностью $k \cdot (H/k) = H$, который затем пропускается через финальный линейный слой для получения выходных вероятностей, что согласуется со стандартной моделью. Заменяя один GRU с $\mathcal{O}(DH + H^2)$ параметров на $k$ меньших GRU, каждый с $\mathcal{O}(DH/k + (H/k)^2)$ параметрами, общее количество обучаемых весов в нашей модели сокращается до $\mathcal{O}\left(k(DH/k + (H/k)^2)\right) = \mathcal{O}(DH + H^2/k)$.





Предложенный метод сжатия архитектуры CRNN на основе ансамблирования компактных декодеров состоит из следующих этапов.

\textbf{Этап 1. Выбор конфигурации модели.} На вход алгоритма подаётся целевая архитектура CRNN с одноголовым GRU-декодером, содержащая $W$ обучаемых параметров. Далее выбирается коэффициент ансамблирования $k \in \{2, 4, 8, \dots\}$, который определяет количество голов в многоголовом декодере. Скрытая размерность каждой головы вычисляется как $h = H/k$, где $H$ --- скрытая размерность исходного GRU. Общее число параметров новой модели сокращается пропорционально коэффициенту $k$: $W' \approx W \cdot \frac{DH + H^2/k}{DH + H^2}$.

\textbf{Этап 2. Инициализация многоголового декодера.} Вместо одного GRU-слоя со скрытой размерностью $H$ создаётся ансамбль из $k$ независимых GRU-блоков. Каждый блок инициализируется случайными весами согласно стандартной процедуре (например, Xavier или Kaiming инициализация) и имеет скрытую размерность $h = H/k$. Важно отметить, что все головы имеют одинаковую архитектуру, но различные обучаемые параметры, что позволяет каждой голове специализироваться на различных аспектах временных зависимостей во входном сигнале.

\textbf{Этап 3. Прямой проход.} В процессе инференса или обучения входная последовательность признаков $X = (x_1, \dots, x_T)$, полученная от CNN-энкодера, подаётся параллельно на все $k$ GRU-голов. Каждая голова независимо обрабатывает последовательность, формируя своё скрытое состояние $h_t^{(i)} \in \mathbb{R}^{H/k}$ для каждого временного кадра $t$. Выходы всех голов конкатенируются вдоль оси размерности признаков, образуя итоговое скрытое состояние $h_t = \text{Concat}(h_t^{(1)}, \dots, h_t^{(k)}) \in \mathbb{R}^H$, которое по размерности полностью соответствует скрытому состоянию исходного одноголового GRU. Полученная последовательность $h_t$ подаётся на вход финального линейного слоя, который вычисляет выходные вероятности для каждого класса звуковых событий.

\textbf{Этап 4. Обратный проход и обновление параметров.} Для обучения модели используется стандартный алгоритм обратного распространения ошибки. Градиенты функции потерь распространяются через финальный линейный слой, затем через операцию конкатенации и независимо через каждую из $k$ GRU-голов. Поскольку головы не имеют общих параметров, градиенты для каждой головы вычисляются независимо, что позволяет эффективно обучать все компоненты ансамбля без возникновения интерференции. Обновление параметров выполняется с использованием выбранного оптимизатора (например, AdamW) и планировщика скорости обучения.

\textbf{Этап 5. Оценка и выбор эффективной конфигурации.} Для заданной архитектуры и датасета проводится серия экспериментов с различными значениями коэффициента ансамблирования $k$. Для каждой конфигурации вычисляются метрики качества (F1-score, PSDS) и сложности модели (число параметров, MACs). Эффективной считается конфигурация, обеспечивающая наилучший компромисс между точностью предсказаний и вычислительной эффективностью. Например, можно выбрать конфигурацию, демонстрирующую наибольшую точность при использовании ограниченного числа обучаемых парметров. С другой стороны, есть возможность выбрать ансмабль наименьшего размера, предсказывающий ответ с точностью, не меньшей заданной.

\begin{figure}[t]
    \centering
    \includegraphics[width=0.8\linewidth]{kgru.png}
    \caption{Процедура инференса для многоголового GRU-декодера}
	\label{fig:kgru}
\end{figure}

Алгоритм~\ref{alg:mhgru} представляет процедуру обучения многоголового GRU-декодера в рамках задачи детектирования звуковых событий.

\begin{algorithm}[t]
    \caption{Обучение многоголового GRU-декодера для SED}
    \label{alg:mhgru}
    \begin{algorithmic}[1]
        \Require{Обучающая выборка $\mathcal{D} = \{(X_j, Y_j^{\text{true}})\}_{j=1}^{N}$, количество голов $k$, скрытая размерность $H$, число эпох $E$, скорость обучения $\eta$, размер батча $B$}
        \Ensure{Обученный многоголовый GRU-декодер с параметрами $\{\theta_D^{(i)}\}_{i=1}^{k}$ и весами финального слоя $W_{\text{out}}, b_{\text{out}}$}
        
        \State{$h \gets H/k$ \Comment{Вычисление скрытой размерности каждой головы}}
        \State{Инициализировать параметры $\{\theta_D^{(i)}\}_{i=1}^{k}$, $W_{\text{out}}$, $b_{\text{out}}$}
        
        \For{$epoch \gets 1$ \textbf{to} $E$}
            \For{each batch $(X, Y^{\text{true}})$ of size $B$}
                \Comment{Прямой проход}
                \State{$H_{\text{prev}} \gets \mathbf{0}_{B \times k \times h}$ \Comment{Инициализация скрытых состояний для батча}}
                \For{$t \gets 1$ \textbf{to} $T$}
                    \For{$i \gets 1$ \textbf{to} $k$}
                        \State{$h_t^{(i)} \gets \text{GRU}^{(i)}(X[:, t, :], H_{\text{prev}}[:, i, :]; \theta_D^{(i)})$}
                    \EndFor
                    \State{$h_t \gets \text{Concat}(h_t^{(1)}, \dots, h_t^{(k)})$ \Comment{Размерность: $B \times H$}}
                    \State{$y_t \gets \sigma(\text{Linear}(h_t; W_{\text{out}}, b_{\text{out}}))$ \Comment{Размерность: $B \times C$}}
                \EndFor
                
                \Comment{Вычисление функции потерь}
                \State{$\mathcal{L} \gets \frac{1}{B \cdot T} \sum_{j=1}^{B} \sum_{t=1}^{T} \text{BCE}(y_{j,t}, Y_{j,t}^{\text{true}})$}
                
                \Comment{Обратный проход и обновление параметров}
                \State{$\nabla \mathcal{L} \gets \text{Backward}(\mathcal{L})$}
                \For{$i \gets 1$ \textbf{to} $k$}
                    \State{$\theta_D^{(i)} \gets \theta_D^{(i)} - \eta \cdot \nabla_{\theta_D^{(i)}} \mathcal{L}$}
                \EndFor
                \State{$W_{\text{out}} \gets W_{\text{out}} - \eta \cdot \nabla_{W_{\text{out}}} \mathcal{L}$}
                \State{$b_{\text{out}} \gets b_{\text{out}} - \eta \cdot \nabla_{b_{\text{out}}} \mathcal{L}$}
            \EndFor
        \EndFor
        
        \State{\Return{$\{\theta_D^{(i)}\}_{i=1}^{k}$, $W_{\text{out}}$, $b_{\text{out}}$}}
    \end{algorithmic}
\end{algorithm}

Процедура инференса для многоголового GRU-декодера представлена в Алгоритме~\ref{alg:mhgru_infer} и на Рис.~\ref{fig:kgru}.

\begin{algorithm}[t]
    \caption{Инференс многоголового GRU-декодера}
    \label{alg:mhgru_infer}
    \begin{algorithmic}[1]
        \Require{Входная последовательность $X = (x_1, \dots, x_T)$, обученные параметры $\{\theta_D^{(i)}\}_{i=1}^{k}$, $W_{\text{out}}$, $b_{\text{out}}$, количество голов $k$}
        \Ensure{Выходные вероятности $Y = (y_1, \dots, y_T)$}
        
        \State{$h_{\text{prev}}^{(i)} \gets \mathbf{0}_{h} \quad \forall i \in \{1, \dots, k\}$}
        \For{$t \gets 1$ \textbf{to} $T$}
            \For{$i \gets 1$ \textbf{to} $k$}
                \State{$h_t^{(i)} \gets \text{GRU}^{(i)}(x_t, h_{t-1}^{(i)}; \theta_D^{(i)})$}
            \EndFor
            \State{$h_t \gets \text{Concat}(h_t^{(1)}, \dots, h_t^{(k)})$}
            \State{$y_t \gets \sigma(\text{Linear}(h_t; W_{\text{out}}, b_{\text{out}}))$}
        \EndFor
        
        \State{\Return{$Y = (y_1, \dots, y_T)$}}
    \end{algorithmic}
\end{algorithm}

Ключевые особенности предложенного метода, отражённые в псевдокоде:

\begin{enumerate}
    \item \textbf{Параллелизм:} Вычисления для каждой головы $i$ могут выполняться независимо, что позволяет эффективно использовать предложенную архитектуру на устройствах с несколькими ядрами.
    
    \item \textbf{Совместимость:} Благодаря конкатенации выходов размерность скрытого состояния $h_t$ остаётся равной $H$, что обеспечивает полную совместимость с финальным линейным слоем и не требует изменений в остальной архитектуре модели.
    
    \item \textbf{Отсутствие интерференции:} Поскольку каждая голова имеет собственные независимые параметры, обновление градиентов не создаёт конфликтов между головами, что упрощает обучение и позволяет каждой голове специализироваться на различных временных паттернах.
\end{enumerate}











\section{Экспериментальные оценки метода сжатия архитектуры CRNN на основе ансамблирования семейства компактных декодеров} \label{sec:exp_compress_gru}

В данной работе используется набор данных DESED~\cite{Turpault2019_DCASE}, который содержит $85.1$ часов $10$-секундных записей с метками различной детализации: $9.6$ часов сильно размеченных примеров, включающих точные временные метки возникновения событий; $4.4$ часов слабо размеченных примеров, указывающих лишь на присутствие типов событий; $27.8$ часов синтетически сгенерированных данных; и $3.3$ часов валидационных данных. Все аудиообразцы передискретизируются до частоты дискретизации $16$ кГц и затем преобразуются в логарифмические мел-спектрограммы. Эти спектрограммы генерируются с использованием $128$-канальных фильтров мел-шкалы, вычисляемых по окну длительностью $128$ мс с шагом $10$ мс. Кроме того, применяется аугментация маскированием спектрограммы с максимальным коэффициентом маскирования $15\%$.

Учитывая, что набор данных наполовину состоит из немаркированных примеров, мы применяем дистилляцию знаний из современного подхода, предложенного Schmid~\cite{Schmid2024}, для решения этой задачи. В частности, мы используем классическую soft-дистилляцию, задействуя стандартную среднеквадратичную ошибку (MSE) между предсказаниями учителя и ученика. В процессе обучения мы используем размер батча $48$ образцов. Оптимизация выполняется с помощью оптимизатора AdamW с планировщиком скорости обучения по косинусному затуханию, где максимальная скорость обучения установлена на $10^{-4}$. Модели обучаются с инициализации случайными значениями по умолчанию в течение $500$ эпох до сходимости, причём первые $10\%$ эпох отведены для стадии прогрева. Для обеспечения надёжности и воспроизводимости мы приводим средние значения метрик по трём независимым экспериментальным запускам. Наблюдается, что стандартное отклонение по всем запускам остаётся в пределах $1\%$ от относительного значения метрики для всех экспериментальных установок.

Предложенную модель оценивается с использованием двух различных групп метрик: одна для оценки точности предсказаний, а другая --- для оценки сложности модели. Первая группа метрик включает $F_1$-score и PSDS~\cite{Ebbers2022} для оценки точности предсказаний задачи SED, с гиперпараметрами, описанными в Таблице~\ref{tab:metrics_hyp}. Вторая группа фокусируется на сложности модели и включает количество обучаемых параметров.

\begin{table}[h]
  \caption{Гиперпараметры метрик оценки}
  \label{tab:metrics_hyp}
  \centering
  \begin{tabular}{|l|l|l|}
    \hline
    \textbf{Метрика} & \textbf{Название} & \textbf{Значение} \\
    \hline
    $F_1$ & Collar & $200$ мс \\
    \hline
    PSDS & Detection Tolerance & $0.7$ \\
    & Ground Truth intersection & $0.7$ \\
    & Cost of instability across class & $1$ \\
    & Cost of CTs on user experience) & $0$ \\
    & Maximum False Positive rate & $100$ \\
    \hline
    \multicolumn{3}{l}{\footnotesize{${}^1$} Cross-triggers --- подмножество ложноположительных срабатываний,} \\
    \multicolumn{3}{l}{\footnotesize{}\ \ \,\,соответствующих другому помеченному классу в многоклассовой системе} \\
  \end{tabular}
\end{table}

\begin{table}
  \caption{Детали архитектуры рассматриваемых одно- и многоголовых моделей}
  \label{tab:models_arch}
  \centering
  \begin{tabular}{|l|c|c|l|}
    \hline
    \textbf{Модель} & \textbf{Размер, М${}^{1}$} & \textbf{Головы} & \textbf{Каналы в энкодере} \\
    \hline
    $M_2(1)$ & $2$ & $1$ & $[8,16,32,64,128,208,208]$ \\
    $M_2(2)$ & $1.5$ & $2$ & \\
    $M_2(4)$ & $1.3$ & $4$ & \\
    $M_2(8)$ & $1.1$ & $8$ & \\
    \hline
    $M_{3.5}(1)$ & $3.5$ & $1$ & $[16,32,64,128,128,274, 274]$ \\
    $M_{3.5}(2)$ & $2.6$ & $2$ & \\
    $M_{3.5}(4)$ & $2.2$ & $4$ & \\
    $M_{3.5}(8)$ & $1.9$ & $8$ & \\
    \hline
    $M_5(1)$ & $5$ & $1$ & $[32,64,128,256,256,292,292]$ \\
    $M_5(2)$ & $4$ & $2$ & \\
    $M_5(4)$ & $3.5$ & $4$ & \\
    $M_5(8)$ & $3.2$ & $8$ & \\
    \hline
    $M_{0.5}(1)$ & $0.5$ & $1$ & $[4,8,16,32,32,108,108]$ \\
    $M_{1.1}(1)$ & $1.1$ & $1$ & $[8,16,32,64,64,157,157]$ \\
    $M_{2.2}(1)$ & $2.2$ & $1$ & $[16,32,64,128,128,210,210]$ \\
    $M_4(1)$ & $4$ & $1$ & $[16,32,64,128,128,296,296]$ \\
    \hline
    \multicolumn{4}{l}{\footnotesize{${}^1$} "M" соответствует миллионам} \\
  \end{tabular}
\end{table}

В экспериментах используется свёрточная нейронная сеть (CNN), состоящая из семи последовательных блоков, в качестве энкодера. Каждый блок включает свёрточный слой с размером ядра $3$, за которым следуют батч нормализация, функция активации ReLU и усредняющий пулинг. Энкодер обрабатывает входную логарифмическую мел-спектрограмму, чтобы получить последовательность $H$-мерных векторов, которые затем передаются в GRU-декодер. Чтобы оценить влияние нашего предложенного метода на размер и производительность модели, проводятся эксперименты с различными конфигурациями, регулируя количество каналов в энкодере и скрытый размер декодера. Этот подход позволяет нам создать серию моделей с разным количеством обучаемых параметров, что облегчает оценку в различных сценариях. Рассматривается три модели с $2$, $3.5$ и $5$ миллионами обучаемых параметров соответственно. Для каждой модели исследуется многоголовые конфигурации с $1$, $2$, $4$ и $8$ головами. Обозначим конфигурацию модели, изначально имеющую $W$ обучаемых весов в одноголовом режиме, которая преобразуется в модель с $k$ головами GRU, как $M_{W}(k)$. Скрытый размер модели декодера равен количеству каналов в последнем слое модели энкодера. Таблица~\ref{tab:models_arch} представляет всестороннюю характеристику предложенных моделей. Кроме того, чтобы оценить вклад многоголового декодера, одноголовые стандартные сети аналогичного размера обучаются и сравниваются с их многоголовыми аналогами. В качестве базовых моделей рассматриваются современные модели низкой сложности из~\cite{He2022,Kim2022b}. Чтобы обеспечить справедливое сравнение, предложенный подход сравнивается с версиями, которые не включают никаких предобученных вспомогательных моделей.

На основании экспериментальных результатов, представленных в Таблице~\ref{tab:exp_res}, можно наблюдать, что замена стандартной одноголовой GRU-модели на предложенную нами многоголовую GRU не только сохраняет точность предсказаний, но и улучшает её, одновременно значительно сокращая размер модели. В частности, для модели $M_2$ замена одноголовой версии на двухголовую приводит к увеличению $F_1$-score с $60.55\%$ до $61.14\%$, улучшению PSDS с $0.4855$ до $0.4875$ и сокращению размера модели с $2$ миллионов параметров до $1.5$ миллионов, что представляет собой относительное уменьшение на $25\%$. Для модели $M_{3.5}$ замена одной головы на четыре приводит к незначительному снижению $F_1$-score с $61.56\%$ до $61.44\%$, в то время как PSDS увеличивается с $0.4935$ до $0.4950$. Примечательно, что размер модели значительно сокращается с $3.5$ миллионов до $2.2$ миллионов параметров. Наконец, для модели $M_5$ замена одной головы на восемь приводит к улучшению производительности: $F_1$-score увеличивается с $61.07\%$ до $62.53\%$, PSDS улучшается с $0.4905$ до $0.4979$, а размер модели уменьшается с $5$ миллионов до $3.2$ миллионов параметров. В целом, наиболее точная конфигурация, $M_{5}(8)$, превосходит базовую модель на $4.3\%$ по абсолютному значению $F_1$-score и на $0.02$ по PSDS, сокращая размер модели до трёх раз.

\begin{table}[t]
  \caption{Сравнение базовых, одно- и многоголовых моделей}
  \label{tab:exp_res}
  \centering
  \begin{tabular}{|l|c|c|c|}
    \hline
    \textbf{Модель} & \textbf{Размер, М${}^{1}$} & $F_1$-\textbf{score} & \textbf{PSDS} \\
    \hline
    Базовая~\cite{He2022} & $15$ & $58\%$ & $0.4743$ \\
    Базовая~\cite{Kim2022b} & $10$ & $58.22\%$ & $0.456$ \\
    \hline
    $M_2(1)$ & $2$ & $60.55\%$ & $0.4855$ \\
    $M_2(2)$ & $1.5$ & $61.14\%$ & $0.4875$ \\
    $M_2(4)$ & $1.3$ & $59.63\%$ & $0.4907$ \\
    $M_2(8)$ & $1.1$ & $58.84\%$ & $0.4759$ \\
    \hline
    $M_{3.5}(1)$ & $3.5$ & $61.56\%$ & $0.4935$ \\
    $M_{3.5}(2)$ & $2.6$ & $61.33\%$ & $0.4940$ \\
    $M_{3.5}(4)$ & $2.2$ & $61.41\%$ & $0.4950$ \\
    $M_{3.5}(8)$ & $1.9$ & $60.39\%$ & $0.4984$ \\
    \hline
    $M_{5}(1)$ & $5$ & $61.07\%$ & $0.4905$ \\
    $M_{5}(2)$ & $4$ & $61.66\%$ & $0.4964$ \\
    $\textbf{M}_{5}(8)$ & $\textbf{3.2}$ & $\textbf{62.53\%}$ & $\textbf{0.4979}$ \\
    \hline
    \multicolumn{4}{l}{\footnotesize{${}^1$} "M" соответствует миллионам} \\
  \end{tabular}
\end{table}

\begin{table}[t]
  \caption{Сравнение прямого увеличения модели с предложенным многоголовым GRU}
  \label{tab:exp_res_width_vs_mh_gru}
  \centering
  \begin{tabular}{|l|c|c|c|}
    \hline
    \textbf{Модель} & \textbf{Размер, М${}^{1}$} & $F_1$-\textbf{score} & \textbf{PSDS} \\
    \hline
    $M_{1.1}(1)$ & $1.1$ & $59.34\%$ & $0.4800$ \\
    $M_{2}(1)$ & $2$ & $60.55\%$ & $0.4855$ \\
    $M_{2.2}(1)$ & $2.2$ & $61.16\%$ & $0.4914$ \\
    $M_{3.5}(1)$ & $3.5$ & $61.56\%$ & $0.4935$ \\
    $M_{4}(1)$ & $4$ & $60.54\%$ & $0.4970$ \\    
    \hline
    $M_2(2)$ & $1.5$ & $61.14\%$ & $0.4875$ \\
    $M_{3.5}(4)$ & $2.2$ & $61.41\%$ & $0.4950$ \\
    $M_5(8)$ & $3.2$ & $62.53\%$ & $0.4979$ \\
    $M_5(4)$ & $3.5$ & $61.72\%$ & $0.5015$ \\
    \hline
    \multicolumn{4}{l}{\footnotesize{${}^1$} "M" соответствует миллионам} \\
  \end{tabular}
\end{table}

Разработка наиболее эффективной архитектуры модели является критически важным аспектом решения сложных задач в машинном обучении. Прямолинейный подход к улучшению производительности заключается в увеличении размера модели путём добавления большего количества слоёв или расширения размерности скрытого состояния. Однако, как показано в Таблице~\ref{tab:exp_res_width_vs_mh_gru}, наш предложенный метод предлагает более эффективную стратегию для достижения более высокой точности предсказаний по сравнению с простым увеличением скрытого размера. В частности, при сравнении моделей с увеличенными скрытыми размерами наш подход даёт существенные результаты. Например, вместо масштабирования модели с $1.1$ миллиона до $2$ миллионов параметров путём увеличения её скрытого размера, более выгодно использовать модель $M_2(2)$, поскольку она демонстрирует большую точность. Аналогично, модель $M_{3.5}(4)$ превосходит переход от $M_2(1)$ к $M_{2.2}(1)$, а модель $M_5(8)$ предпочтительнее, чем масштабирование от $M_{2.2}(1)$ до $M_{3.5}(1)$. Более того, модель $M_5(4)$ обеспечивает лучшую производительность, чем увеличение от $M_{3.5}(1)$ до $M_4(1)$. Эти результаты подчёркивают эффективность нашего подхода в достижении более высокой точности без полагания исключительно на увеличение размера модели.

Чтобы лучше понять влияние замены одного GRU на серию меньших GRU, предполагатся, что рассматриваемые конфигурации моделей могут быть не оптимальными с точки зрения скрытого размера. В частности, было проведено исследование того, может ли одноголовый GRU с уменьшенным скрытым размером достичь лучшей точности предсказаний по сравнению с предложенным многоголовым подходом. Чтобы проверить это предположение, скрытый размер одноголовых моделей уменьшается вдвое, преобразуя $M_2(1)$, $M_{3.5}(1)$ и $M_5(1)$ в $M_{1.1}(1)$, $M_{1.9}(1)$ и $M_{3.2}(1)$ соответственно. Затем сравниваеnтся их точность предсказаний с многоголовыми GRU-моделями того же размера. Как показано в Таблице~\ref{tab:exp_res_smaller_hs}, наши предложенные многоголовые модели последовательно превосходят одноголовые версии для моделей с $1.9$ и $3.2$ миллионами обучаемых параметров. Однако для чрезвычайно малых моделей с $1.1$ миллионом параметров одноголовая версия демонстрирует немного лучшую производительность. Это позволяет предположить, что преимущества нашего подхода становятся более выраженными с увеличением размера модели.

\begin{table}[t]
  \caption{Сравнение многоголового GRU с одноголовым GRU с меньшим скрытым размером}
  \label{tab:exp_res_smaller_hs}
  \centering
  \begin{tabular}{|l|c|c|c|c|}
    \hline
    \textbf{Модель} & \textbf{Размер, М${}^{1}$} & $F_1$-\textbf{score} & \textbf{PSDS} \\
    \hline
    $M_{1.1}(1)$ & $1.1$ & $60.33\%$ & $0.4825$ \\
    $M_{2}(8)$ & $1.1$ & $58.84$ & $0.4792$ \\
    \hline
    $M_{1.9}(1)$ & $1.9$ & $59.94\%$ & $0.4875$ \\
    $M_{3.5}(8)$ & $1.9$ & $60.39$ & $0.498$ \\
    \hline
    $M_{3.2}(1)$ & $3.2$ & $61.51\%$ & $0.4922$ \\
    $M_{5}(8)$ & $3.2$ & $62.53$ & $0.4979$ \\
    \hline
    \multicolumn{4}{l}{\footnotesize{${}^1$} "M" соответствует миллионам} \\
  \end{tabular}
\end{table}

Наконец, учитывая, что современный подход к решению задачи SED включает использование вспомогательных векторных представлений BEATs, предложенный метод оценивается в этом контексте. В частности, рассматриваемый подход тестируется, добавляя векторные представления от предобученной модели BEATs~\cite{chen2023beats}, при этом сравниваем размеры моделей, не учитывая затраты на хранение и вычисления для большого трансформера. Мы дополняем модели $M_5(1)$, $M_5(2)$, $M_5(4)$ и $M_5(8)$ векторными представлениями BEATs и сравниваем их с современным подходом, предложенным победителями DCASE 2023 Task 4~\cite{Kim2023}. Экспериментальные результаты, представленные в Таблице~\ref{tab:exo_res_beats}, показывают, что влияние разделения одноголового GRU на многоголовый становится более значительным при использовании дополнительных векторных представлений BEATs. Увеличение количества голов в два раза приводит к значительному снижению $F_1$-score на $1\%$ в абсолютном выражении и уменьшению PSDS на $0.002$. Эта деградация, вероятно, связана с несоответствием между размером векторных представлений BEATs, равным $768$, и значительно меньшим скрытым размером GRU, что уменьшает влияние векторных представлений GRU на общую производительность модели. Тем не менее, наш предложенный подход демонстрирует конкурентоспособную производительность по сравнению с базовыми моделями, особенно учитывая, что авторы~\cite{Kim2023} используют обширный ансамбль из $46$ моделей и применяют дополнительные внешние наборы данных.

\begin{table}[t]
  \caption{Сравнение базовых, одно- и многоголовых моделей в случае использования вспомогательных векторных представлений BEATs}
  \label{tab:exo_res_beats}
  \centering
  \begin{tabular}{|l|c|c|c|}
    \hline
    \textbf{Модель} & \textbf{Размер, М${}^{1}$} & $F_1$-\textbf{score} & \textbf{PSDS} \\
    \hline
    Базовая~\cite{Kim2023} & $184$ & $65.6\%$ & $0.5667$ \\
    \hline
    $M_5(1)$ & $6.3$ & $65.43\%$ & $0.5117$ \\
    $M_5(2)$ & $5.3$ & $64.80\%$ & $0.5172$ \\
    $M_5(4)$ & $4.8$ & $63.69\%$ & $0.5092$ \\
    $M_5(8)$ & $4.6$ & $62.95\%$ & $0.5067$ \\
    \hline
    \multicolumn{4}{l}{\footnotesize{${}^1$} "M" соответствует миллионам} \\
  \end{tabular}
\end{table}

\section{Ограничения метода сжатия архитектуры CRNN на основе
ансамблирования семейства компактных декодеров} \label{sec:compress_gru_limit}

Хотя наш предложенный подход демонстрирует улучшения в сохранении качества модели при значительном сокращении её размера, наша работа ограничена кругом рассматриваемых моделей энкодеров. В частности, мы сосредотачиваемся исключительно на свёрточных нейронных сетях (CNN) в качестве моделей энкодеров, в то время как другие мощные архитектуры, такие как трансформеры, Conformer~\cite{gulati20_interspeech} и энкодеры на основе LSTM, остаются неисследованными. Кроме того, мы ограничиваем наше исследование декодерами на основе GRU, оставляя открытыми вопросы о применимости нашего подхода к другим архитектурам декодеров, таким как LSTM, которые обладают несколько иными структурными свойствами. Более того, основной целью данной работы является разработка память-эффективных моделей, и поэтому мы не исследуем влияние нашего подхода на модели большего размера, что остаётся важным направлением для будущих исследований. Ещё одно ограничение возникает из-за нашей зависимости от дистилляции знаний в пайплайне обучения, что оставляет неопределённость в отношении эффективности нашей техники в сценариях обучения с учителем, с частичным привлечением учителя или без учителя. Наконец, наша многоголовая рекуррентная нейронная сеть использует серию малых GRU с одинаковыми скрытыми размерами. Однако имеет место предположение, что большая разнородность в ансамбле, например, использование меньших сетей с различными скрытыми размерами, может привести к улучшению производительности. Исследование этой возможности представляет собой важную область для будущих исследований.

















\section*{Выводы по главе~\ref{chapt2}} \label{intro_conclusions}
\addcontentsline{toc}{section}{\protect\numberline{}Выводы по главе~\ref{chapt2}}

В данной главе была исследована задача разработки память-эффективной архитектуры для детектирования звуковых событий (SED) и предложен метод сжатия CRNN на основе ансамблирования семейства компактных декодеров.

\textbf{1. Анализ проблемы и постановка задачи.} Проведён анализ современных подходов к решению задачи SED, которые основаны на использовании крупных трансформер-моделей с миллиардами параметров (PaSST, BEATs, ATST) либо на гибридных архитектурах, комбинирующих CNN с векторными представлениями от предобученных моделей. Установлено, что подобные системы непригодны для развертывания на низкоресурсных устройствах. Определено, что ключевым узлом, определяющим сложность компактных CRNN-архитектур, является рекуррентный декодер, в частности блок GRU, параметрическая сложность которого составляет $\mathcal{O}(HD + H^2)$.

\textbf{2. Разработка метода.} Предложена новая архитектура \textbf{многоголового GRU-декодера}, основанная на принципах низкоранговой адаптации (LoRa), ансамблирования моделей и механизма многоголового внимания. Метод заключается в замене одного GRU со скрытым размером $H$ на ансамбль из $k$ параллельных GRU (голов) со скрытым размером $H/k$. Выходы голов конкатенируются, формируя вектор исходной размерности $H$, что позволяет снизить общее количество параметров декодера с $\mathcal{O}(DH + H^2)$ до $\mathcal{O}(DH + H^2/k)$.

\textbf{3. Экспериментальная верификация.} Метод был всесторонне протестирован на наборе данных DESED в рамках задачи DCASE Task 4. Основные экспериментальные результаты подтвердили его эффективность:
\begin{itemize}
    \item Для конфигураций моделей различного размера ($2$, $3.5$ и $5$ млн параметров) замена одноголового декодера на многоголовый (с $2$, $4$, $8$ головами) позволила \textbf{сохранить или улучшить точность предсказаний при одновременном значительном сокращении размера модели}. Наилучший результат продемонстрировала конфигурация $M_5(8)$, которая при $3.2$ млн параметров достигла $F_1$-score $62.53\%$ и PSDS $0.4979$, превзойдя базовые модели низкой сложности на $4.3\%$ по $F_1$-score.
    \item Показано, что предложенная стратегия \textbf{более эффективна для повышения точности, чем простое увеличение скрытого размера модели} (увеличение width). Например, модель $M_5(8)$ ($3.2$ млн параметров) превзошла по точности модель $M_{3.5}(1)$ ($3.5$ млн параметров), полученную путём масштабирования.
    \item Установлено, что преимущества метода становятся \textbf{более выраженными с ростом размера исходной модели}. Для очень компактных моделей (около $1$ млн параметров) выгода от многоголовости минимальна.
    \item В условиях использования дополнительных, богатых векторных представлений от крупной предобученной модели BEATs, разделение GRU на головы \textbf{приводит к снижению точности}. Это указывает на то, что при наличии высокоуровневых признаков роль и сложность рекуррентного модуля может быть уменьшена, и его дальнейшая декомпозиция становится контрпродуктивной.
\end{itemize}

\textbf{4. Ограничения и перспективы.} Определены основные ограничения исследования: фокус исключительно на CNN-энкодерах и GRU-декодерах, зависимость обучающего пайплайна от дистилляции знаний, а также использование голов с одинаковым размером. Намечены перспективные направления для будущих исследований, включая адаптацию метода к другим типам энкодеров (трансформеры, Conformer) и декодеров (LSTM), исследование неравномерных ансамблей и оценку метода в полностью контролируемых сценариях обучения.

Таким образом, в главе предложен, реализован и экспериментально обоснован эффективный метод сжатия рекуррентного декодера в CRNN-архитектурах для SED, который позволяет достигать компромисса между точностью и объёмом используемой памяти, что является критически важным для внедрения систем аудиоанализа в низкоресурсные устройства.

% \section{Одиночное изображение} \label{sect2_1}

% \begin{figure}[ht] 
%   \center
%   \includegraphics [scale=0.27] {latex}
%   \caption{TeX.} 
%   \label{img:latex}  
% \end{figure}

% %\newpage
% %============================================================================================================================
% \section{Длинное название параграфа, в котором мы узнаём как сделать две картинки с общим номером и названием} \label{sect2_2}

% А это две картинки под общим номером и названием:
% \begin{figure}[ht]
%   \begin{minipage}[ht]{0.49\linewidth}
%     \center{\includegraphics[width=0.5\linewidth]{knuth1} \\ а)}
%   \end{minipage}
%   \hfill
%   \begin{minipage}[ht]{0.49\linewidth}
%     \center{\includegraphics[width=0.5\linewidth]{knuth2} \\ б)}
%   \end{minipage}
%   \caption{Очень длинная подпись к изображению, на котором представлены две фотографии Дональда Кнута}
%   \label{img:knuth}  
% \end{figure}

% Те~же~две картинки под~общим номером и~названием, но с автоматизированной нумерацей подрисунков посредством пакета \verb|subcaption|:
% \begin{figure}[ht]
%     \center{
%         \hfill
%         \subcaptionbox[List-of-Figures entry]{Первый подрисунок\label{img:knuth_2_1}} {\includegraphics[width=0.25\linewidth]{knuth1}}%
%         \hfill       
%         \subcaptionbox{Второй подрисунок\label{img:knuth_2_2}} {\includegraphics[width=0.25\linewidth]{knuth2}}
%         \hfill
%     }
    
%     \onehalfspacing{% внутри окружения figure набитый текст идёт через одинарный интервал, потому применяем эту команду пакета setspace. Возможно это временный "костыль", до появления соответствующей настройки в преамбуле
%     Подрисуночный текст, описывающий обозначения, например. Согласно ГОСТ 2.105, пункт 4.3.1, располагается перед наименованием рисунка.
%     }
%     \caption{Очень длинная подпись к второму изображению, на котором представлены две фотографии Дональда Кнута} % Этот текст попадает в названия рисунков в списке рисунков
%     \label{img:knuth_2}  
% \end{figure}


% На рисунке~\ref{img:knuth_2_1} показан Дональд Кнут без головного убора. На рисунке~\ref{img:knuth_2}\subref*{img:knuth_2_2}  показан Дональд Кнут в головном уборе.

% %\newpage
% %============================================================================================================================
% \section{Пример вёрстки списков} \label{sect2_3}

% \noindent Нумерованный список:
% \begin{enumerate}
%   \item Первый пункт.
%   \item Второй пункт.
%   \item Третий пункт.
% \end{enumerate}

% \noindent Маркированный список:
% \begin{itemize}
%   \item Первый пункт.
%   \item Второй пункт.
%   \item Третий пункт.
% \end{itemize}

% \noindent Вложенные списки:
% \begin{itemize}
%   \item Имеется маркированный список.
%   \begin{enumerate}
%     \item В нём лежит нумерованный список,
%     \item в котором
%     \begin{itemize}
%       \item лежит ещё один маркированный список.
%     \end{itemize}    
%   \end{enumerate}
% \end{itemize}


% \section{Пробелы}

% В~русском наборе принято:
% \begin{itemize}
%     \item единицы измерения, знак процента отделять пробелами от~числа: 10~кВт, 15~\% (согласно ГОСТ 8.417, раздел 8);
%     \item $\tg 20^\circ$, но: 20~${}^\circ$C (согласно ГОСТ 8.417, раздел 8);
%     \item знак номера, параграфа отделять от~числа: №~5, \S~8;
%     \item стандартные сокращения: т.\:е., и~т.\:д., и~т.\:п.;
%     \item неразрывные пробелы в~предложениях.
% \end{itemize}

% \section{Математика}

% Русская традиция начертания греческих букв отличается от~западной. Это исправляется серией \verb|\renewcommand|.
% \begin{itemize}
%     \item[До:] $ \epsilon \ge \phi$, $\phi \leq \epsilon$, $\kappa \in \emptyset$.
%     \renewcommand{\epsilon}{\ensuremath{\varepsilon}}
%     \renewcommand{\phi}{\ensuremath{\varphi}}
%     \renewcommand{\kappa}{\ensuremath{\varkappa}}
%     \renewcommand{\le}{\ensuremath{\leqslant}}
%     \renewcommand{\leq}{\ensuremath{\leqslant}}
%     \renewcommand{\ge}{\ensuremath{\geqslant}}
%     \renewcommand{\geq}{\ensuremath{\geqslant}}
%     \renewcommand{\emptyset}{\varnothing}
%     \item[После:] $\epsilon \ge \phi$, $\phi \leq \epsilon$, $\kappa \in \emptyset$.
% \end{itemize}

% Кроме того, принято набирать греческие буквы вертикальными, что решается подключением пакета \verb|upgreek| (см. закомментированный блок в \verb|userpackages.tex|) и~аналогичным переопределением в преамбуле (см. закомментированный блок в \verb|userstyles.tex|).


% \section{Кавычки}
% В английском языке приняты одинарные и двойные кавычки в~виде ‘...’ и~“...”. В России приняты французские («...») и~немецкие („...“) кавычки (они называются «ёлочки» и~«лапки», соответственно). <<Лапки>> обычно используются внутри ,,ёлочек``, например, <<... наш гордый ,,Варяг``...>>.

% Французкие левые и правые кавычки набираются
% как лигатуры \verb|<<| и \verb|>>|, а~немецкие левые и правые кавычки набираются как лигатуры \verb|,,| и \verb|‘‘| (\verb|``|).

% Вместо лигатур или команд с~активным символом "\ можно использовать команды \verb|\glqq| и \verb|\grqq| для набора немецких кавычек и команды \verb|\flqq| и \verb|\frqq| для набора французских кавычек. Они определены в пакете \verb|babel|.

% \section{Тире}
% %  babel+pdflatex по умолчанию, в polyglossia надо включать опцией (и перекомпилировать с удалением временных файлов)
% Команда \verb|"---| используется для печати тире в тексте. Оно несколько короче английского длинного тире. Кроме того, команда задаёт небольшую жёсткую отбивку от слова, стоящего перед тире. При этом, само тире не отрывается от слова. После тире следует такая же отбивка от текста, как и перед тире. При наборе текста между словом и командой, за которым она следует, должен стоять пробел.

% В составных словах, таких, как <<Закон Менделеева"--~Клапейрона>>, для печати тире надо использовать команду \verb|"--~|. Она ставит более короткое, по~сравнению с~английским, тире и позволяет делать переносы во втором слове. При~наборе текста команда \verb|"--~| не отделяется пробелом от слова, за которым она следует (\verb|Менделеева"--~|). Следующее за командой слово может быть  отделено от~неё пробелом или перенесено на другую строку.

% Если прямая речь начинается с~абзаца, то перед началом её печатается тире командой
% \verb|"--*|. Она печатает русское тире и жёсткую отбивку нужной величины перед текстом.

% \section{Дефисы и переносы слов}
% %  babel+pdflatex по умолчанию, в polyglossia надо включать опцией (и перекомпилировать с удалением временных файлов)
% Для печати дефиса в~составных словах введены две команды. Команда~\verb|"~| печатает дефис и~запрещает делать переносы в~самих словах, а~команда \verb|"=| печатает дефис, оставляя \TeX ’у право делать переносы в~самих словах.

% В отличие от команды \verb|\-|, команда \verb|"-| задаёт место в~слове, где можно делать перенос, не~запрещая переносы и~в~других местах слова.

% Команда \verb|""| задаёт место в~слове, где можно делать перенос, причём дефис при~переносе в~этом месте не~ставится.

% Команда \verb|",| вставляет небольшой пробел после инициалов с~правом переноса в~фамилии.

% \section{Текст из панграмм и формул}

% Любя, съешь щипцы, "--- вздохнёт мэр, "--- кайф жгуч. Шеф взъярён тчк щипцы с~эхом гудбай Жюль. Эй, жлоб! Где туз? Прячь юных съёмщиц в~шкаф. Экс-граф? Плюш изъят. Бьём чуждый цен хвощ! Эх, чужак! Общий съём цен шляп (юфть) "--- вдрызг! Любя, съешь щипцы, "--- вздохнёт мэр, "--- кайф жгуч. Шеф взъярён тчк щипцы с~эхом гудбай Жюль. Эй, жлоб! Где туз? Прячь юных съёмщиц в~шкаф. Экс-граф? Плюш изъят. Бьём чуждый цен хвощ! Эх, чужак! Общий съём цен шляп (юфть) "--- вдрызг! Любя, съешь щипцы, "--- вздохнёт мэр, "--- кайф жгуч. Шеф взъярён тчк щипцы с~эхом гудбай Жюль. Эй, жлоб! Где туз? Прячь юных съёмщиц в~шкаф. Экс-граф? Плюш изъят. Бьём чуждый цен хвощ! Эх, чужак! Общий съём цен шляп (юфть) "--- вдрызг! Любя, съешь щипцы, "--- вздохнёт мэр, "--- кайф жгуч. Шеф взъярён тчк щипцы с~эхом гудбай Жюль. Эй, жлоб! Где туз? Прячь юных съёмщиц в~шкаф. Экс-граф? Плюш изъят. Бьём чуждый цен хвощ! Эх, чужак! Общий съём цен шляп (юфть) "--- вдрызг! Любя, съешь щипцы, "--- вздохнёт мэр, "--- кайф жгуч. Шеф взъярён тчк щипцы с~эхом гудбай Жюль. Эй, жлоб! Где туз? Прячь юных съёмщиц в~шкаф. Экс-граф? Плюш изъят. Бьём чуждый цен хвощ! Эх, чужак! Общий съём цен шляп (юфть) "--- вдрызг! Любя, съешь щипцы, "--- вздохнёт мэр, "--- кайф жгуч. Шеф взъярён тчк щипцы с~эхом гудбай Жюль. Эй, жлоб! Где туз? Прячь юных съёмщиц в~шкаф. Экс-граф? Плюш изъят. Бьём чуждый цен хвощ! Эх, чужак! Общий съём цен шляп (юфть) "--- вдрызг! Любя, съешь щипцы, "--- вздохнёт мэр, "--- кайф жгуч. Шеф взъярён тчк щипцы с~эхом гудбай Жюль. Эй, жлоб! Где туз? Прячь юных съёмщиц в~шкаф. Экс-граф? Плюш изъят. Бьём чуждый цен хвощ! Эх, чужак! Общий съём цен шляп (юфть) "--- вдрызг! Любя, съешь щипцы, "--- вздохнёт мэр, "--- кайф жгуч. Шеф взъярён тчк щипцы с~эхом гудбай Жюль. Эй, жлоб! Где туз? Прячь юных съёмщиц в~шкаф. Экс-граф? Плюш изъят. Бьём чуждый цен хвощ! Эх, чужак! Общий съём цен шляп (юфть) "--- вдрызг! Любя, съешь щипцы, "--- вздохнёт мэр, "--- кайф жгуч. Шеф взъярён тчк щипцы с~эхом гудбай Жюль. Эй, жлоб! Где туз? Прячь юных съёмщиц в~шкаф. Экс-граф? Плюш изъят. Бьём чуждый цен хвощ! Эх, чужак! Общий съём цен шляп (юфть) "--- вдрызг! Любя, съешь щипцы, "--- вздохнёт мэр, "--- кайф жгуч. Шеф взъярён тчк щипцы с~эхом гудбай Жюль. Эй, жлоб! Где туз? Прячь юных съёмщиц в~шкаф. Экс-граф? Плюш изъят. Бьём чуждый цен хвощ! Эх, чужак! Общий съём цен шляп (юфть) "--- вдрызг! Любя, съешь щипцы, "--- вздохнёт мэр, "--- кайф жгуч. Шеф взъярён тчк щипцы с~эхом гудбай Жюль. Эй, жлоб! Где туз? Прячь юных съёмщиц в~шкаф. Экс-граф? Плюш изъят. Бьём чуждый цен хвощ! Эх, чужак! Общий съём цен шляп (юфть) "--- вдрызг!Любя, съешь щипцы, "--- вздохнёт мэр, "--- кайф жгуч. Шеф взъярён тчк щипцы с~эхом гудбай Жюль. Эй, жлоб! Где туз? Прячь юных съёмщиц в~шкаф. Экс-граф? Плюш изъят. Бьём чуждый цен хвощ! Эх, чужак! Общий съём цен

% Ку кхоро адолэжкэнс волуптариа хаж, вим граэко ыкчпэтында ты. Граэкы жэмпэр льюкяльиюч квуй ку, аэквюы продыжщэт хаж нэ. Вим ку магна пырикульа, но квюандо пожйдонёюм про. Квуй ат рыквюы ёнэрмйщ. Выро аккузата вим нэ.
% \begin{multline*}
% \mathsf{Pr}(\digamma(\tau))\propto\sum_{i=4}^{12}\left( \prod_{j=1}^i\left( \int_0^5\digamma(\tau)e^{-\digamma(\tau)t_j}dt_j \right)\prod_{k=i+1}^{12}\left( \int_5^\infty\digamma(\tau)e^{-\digamma(\tau)t_k}dt_k\right)C_{12}^i \right)\propto\\
% \propto\sum_{i=4}^{12}\left( -e^{-1/2}+1\right)^i\left( e^{-1/2}\right)^{12-i}C_{12}^i \approx 0.7605,\quad \forall\tau\neq\overline{\tau}
% \end{multline*}
% Квуй ыёюз омниюм йн. Экз алёквюам кончюлату квуй, ты альяквюам ёнвидюнт пэр. Зыд нэ коммодо пробатуж. Жят доктюж дйжпютандо ут, ку зальутанде юрбанйтаж дёзсэнтёаш жят, вим жюмо долорэж ратионебюж эа.

% Ад ентэгры корпора жплэндидэ хаж. Эжт ат факэтэ дычэрунт пэржыкюти. Нэ нам доминг пэрчёус. Ку квюо ёужто эррэм зючкёпит. Про хабэо альбюкиюс нэ.
% \[
% \begin{pmatrix}
% a_{11} & a_{12} & a_{13} \\
% a_{21} & a_{22} & a_{23}
% \end{pmatrix}
% \]

% \[
% \begin{vmatrix}
% a_{11} & a_{12} & a_{13} \\
% a_{21} & a_{22} & a_{23}
% \end{vmatrix}
% \]

% \[
% \begin{bmatrix}
% a_{11} & a_{12} & a_{13} \\
% a_{21} & a_{22} & a_{23}
% \end{bmatrix}
% \]
% Про эа граэки квюаыквуэ дйжпютандо. Ыт вэл тебиквюэ дэфянятйоныс, нам жолюм квюандо мандамюч эа. Эож пауло лаудым инкедыринт нэ, пэрпэтюа форынчйбюж пэр эю. Модыратиюз дытыррюизщэт дуо ад, вирйз фэугяат дытракжйт нык ед, дуо алиё каючаэ лыгэндоч но. Эа мольлиз юрбанйтаж зигнёфэрумквюы эжт.

% Про мандамюч кончэтытюр ед. Трётанё прёнкипыз зигнёфэрумквюы вяш ан. Ат хёз эквюедым щуавятатэ. Алёэнюм зэнтынтиаэ ад про, эа ючю мюнырэ граэки дэмокритум, ку про чент волуптариа. Ыльит дыкоры аляквюид еюж ыт. Ку рыбюм мюндй ютенам дуо.
% \begin{align*}
% 2\times 2 &= 4 & 6\times 8 &= 48 \\
% 3\times 3 &= 9 & a+b &= c\\
% 10 \times 65464 &= 654640 & 3/2&=1,5
% \end{align*}

% \begin{equation}
% \begin{aligned}
% 2\times 2 &= 4 & 6\times 8 &= 48 \\
% 3\times 3 &= 9 & a+b &= c\\
% 10 \times 65464 &= 654640 & 3/2&=1,5
% \end{aligned}
% \end{equation}

% Пэр йн тальэ пожтэа, мыа ед попюльо дэбетиз жкрибэнтур. Йн квуй аппэтырэ мэнандря, зыд аляквюид хабымуч корпора йн. Омниюм пэркёпитюр шэа эю, шэа аппэтырэ аккузата рэформйданч ыт, ты ыррор вёртюты нюмквуам $10 \times 65464 = 654640\quad  3/2=1,5$ мэя. Ипзум эуежмод $a+b = c$ мальюизчыт ад дуо. Ад фэюгаят пытынтёюм адвыржаряюм вяш. Модо эрепюят дэтракто ты нык, еюж мэнтётюм пырикульа аппэльлььантюр эа.

% Мэль ты дэлььынётё такематыш. Зэнтынтиаэ конклььюжионэмквуэ ан мэя. Вёжи лебыр квюаыквуэ квуй нэ, дуо зймюл дэлььиката ку. Ыам ку алиё путынт.

% %Большая фигурная скобка только справа
% \[\left.                                                          %ВАЖНО: точка после слова left делает скобку неотображаемой
% \begin{aligned}
% 2 \times x &= 4 \\
% 3 \times y &= 9 \\
% 10 \times 65464 &= z
% \end{aligned}\right\} \]

% Конвынёры витюпырата но нам, тебиквюэ мэнтётюм позтюлант ед про. Дуо эа лаудым копиожаы, нык мовэт вэниам льебэравичсы эю, нам эпикюре дэтракто рыкючабо ыт. Вэрйтюж аккюжамюз ты шэа, дэбетиз форынчйбюж жкряпшэрит ыт прё. Ан еюж тымпор рыфэррэнтур, ючю дольор котёдиэквюэ йн. Зыд ипзум дытракжйт ныглэгэнтур нэ, партым ыкжплььикари дёжжэнтиюнт ад пэр. Мэль ты кытэрож молыжтйаы, нам но ыррор жкрипта аппарэат.

% \[ \frac{m_{t\vphantom{y}}^2}{L_t^2} = \frac{m_{x\vphantom{y}}^2}{L_x^2} + \frac{m_y^2}{L_y^2} + \frac{m_{z\vphantom{y}}^2}{L_z^2} \]

% Вэре льаборэж тебиквюэ хаж ут. Ан пауло торквюатоз хаж, нэ пробо фэугяат такематыш шэа. Мэльёуз пэртинакёа юлламкорпэр прё ад, но мыа рыквюы конкыптам. Хёз квюот пэртинакёа эи, ельлюд трактатоз пэр ад. Зыд ед анёмал льаборэж номинави, жят ад конгуы льабятюр. Льаборэ тамквюам векж йн, пэр нэ дёко диам шапэрэт, экз вяш тебиквюэ элььэефэнд мэдиокретатым.

% Нэ про натюм фюйзчыт квюальизквюэ, аэквюы жкаывола мэль ку. Ад граэкйж плььатонэм адвыржаряюм квуй, вим емпыдит коммюны ат, ат шэа одео квюаырэндум. Вёртюты ажжынтиор эффикеэнди эож нэ, доминг лаборамюз эи ыам. Чэнзэрет мныжаркхюм экз эож, ыльит тамквюам факильизиж нык эи. Квуй ан элыктрам тинкидюнт ентырпрытаряш. Йн янвыняры трактатоз зэнтынтиаэ зыд. Дюиж зальютатуж ыам но, про ыт анёмал мныжаркхюм, эи ыюм пондэрюм майыжтатйж.

```

## Dissertation/part3.tex

```latex
% \chapter{Алгоритм обучения нейронной сети на основе многозадачного обучения на основе переиспользования данных при применении алгоритма mean-teacher} \label{chapt3}

\chapter{Алгоритм обучения многозадачной нейронной сети с применением mean-teacher и переиспользованием данных} \label{chapt3}

\section{Задачи классификации акустической сцены и детекции аудиособытий} \label{sec:classic_asc_sed}

Алгоритмы обучения играют ключевую роль в конвейере разработки нейронных сетей, особенно в контексте многозадачных сценариев, где они отвечают за балансировку вклада разных задач, управление градиентами и минимизацию негативной интерференции. От выбора эффективной стратегии обучения напрямую зависит способность модели формировать общие представления и достигать синергии между задачами. В области аудиоаналитики эта проблема особенно актуальна для двух фундаментальных и ресурсоёмких задач, ставших стандартными бенчмарками благодаря ежегодному международному конкурсу DCASE (Detection and Classification of Acoustic Scenes and Events): классификации акустических сцен (ASC) и детектирования звуковых событий (SED).

\begin{figure}[h]
	\centering
	\includegraphics[width=0.9\linewidth]{images/cp-mobile.png}
	\caption{Блоки одного слоя модели CP-Mobile~\cite{schmid2023cp} для классификации акустических сцен: (1) Переходный блок, (2) Стандартный блок, (3) Блок пространственной понижающей дискретизации}
	\label{fig:cp-mobile}
\end{figure}


Первая задача, известная как \textbf{DCASE Task 1 «Low-Complexity Acoustic Scene Classification»}, заключается в классификации односекундного аудиофрагмента по одной из десяти категорий акустических сцен: «аэропорт», «торговый центр», «метро», «пешеходная зона», «городская площадь», «оживлённая улица», «трамвай», «автобус», «метровагон», «парк». Отличительной особенностью задачи являются жёсткие ограничения на вычислительную сложность модели: её размер не должен превышать 128 КБ, а количество операций умножения-сложения (MACs) ограничено 30 миллионами. На текущий момент наилучший результат на этом треке демонстрирует модель \textbf{CP-Mobile}~\cite{schmid2023cp}, архитектура которой (см. Рис.~\ref{fig:cp-mobile}) насчитывает 61\,148 параметров (в 16-битном представлении) и требует 29\,419\,156 операций, достигая точности (accuracy) 57\%. Для сравнения, базовый подход на основе многослойной свёрточной нейронной сети (CNN) в 2023 году показывал результат около 42.9\%. CP-Mobile представляет собой специализированную 6-слойную CNN, использующую оптимизированные блоки (Transition Block, Standard Block, Spatial Downsampling Block), спроектированные для эффективного извлечения признаков из аудиосигнала в условиях строгих ресурсных ограничений.

Вторая задача, \textbf{DCASE Task 4 «Sound Event Detection with Weak Labels and Synthetic Soundscapes»}, является задачей детектирования с временной локализацией. Для десятисекундной записи и фиксированного набора звуковых событий (например, «звонок будильника», «лай собаки», «человеческая речь») необходимо определить наличие и временные границы каждого события, включая случаи их перекрытия и множественных вхождений. Особенностью задачи является предоставление обучающих данных с разной степенью разметки: полностью размеченный корпус с точными временными метками, слаборазмеченный корпус (только наличие/отсутствие события), неразмеченные записи и синтетически сгенерированные данные с помощью инструмента Scaper~\cite{salamon2017scaper}. Это вынуждает использовать алгоритмы, способные эффективно работать в условиях частичного привлечения экспертных знаний. Наиболее популярной архитектурой для решения данной задачи является \textbf{CRNN (Convolutional Recurrent Neural Network)}, где свёрточные слои извлекают пространственно-временные признаки, а рекуррентные слои (часто двунаправленные GRU или LSTM) моделируют долгосрочные временные зависимости для предсказания на каждом временном шаге. Стандартным алгоритмом обучения в таких условиях является метод \textbf{Mean Teacher}~\cite{tarvainen2017mean}, который использует экспоненциально взвешенное среднее весов модели (учитель) для создания согласованных предсказаний на неразмеченных данных, что позволяет эффективно комбинировать все типы размеченности в рамках единой функции потерь. Современные решения, такие как модель-победитель 2023 года, могут насчитывать около 1 миллиона параметров, требовать до 93 миллионов операций на секунду аудио и достигать метрики Event-Based F1-score на уровне 43.3\%.

\begin{table}[t]
\centering
\caption{Различия между задачами классификации акустических сцен (ASC) и детектирования звуковых событий (SED)}
\label{tab:task_comparison}
\begin{tabular}{|p{6cm}|c|c|}
\hline
\textbf{Характеристика задачи} & \textbf{ASC} & \textbf{SED} \\
\hline
Длительность аудиозаписи, с & 1 & 10 \\
\hline
Максимальный размер модели & 128 КБ & 1 МБ \\
\hline
Объём размеченного тренировочного корпуса данных, ч & 38.8 & 9.6 \\
\hline
Преобладающий алгоритм обучения & Supervised & self-supervised (mean-teacher) \\
\hline
Типичный размер батча (batch size) & 256 & 48 \\
\hline
\end{tabular}
\end{table}

Таким образом, задачи классификации акустических сцен и детектирования звуковых событий представляют собой два важнейших бенчмарка для аудиоаналитики. Для каждой из них разработаны высокоэффективные, но узкоспециализированные решения: CP-Mobile для ASC и CRNN с методами semi-supervised обучения для SED. Отсутствие универсальных подходов, способных решать обе задачи одновременно в условиях ограничений на параметры и операции, вероятно, связано с фундаментальными различиями в их постановках: ASC является задачей классификации целого фрагмента, а SED --- задачей плотного предсказания с временной локализацией. Эти различия влекут за собой несовпадение оптимальных архитектурных решений, гиперпараметров и стратегий обучения, что делает создание единой компактной многозадачной модели комплексной научно-технической проблемой (см. таблицу~\ref{tab:task_comparison}).










\section{Алгоритм Mean Teacher: принцип работы и применение в SED}
\label{sec:mean_teacher}

Алгоритм \textbf{Mean Teacher}~\cite{tarvainen2017mean} представляет собой метод полуконтролируемого обучения (semi-supervised learning), который позволяет эффективно использовать как размеченные, так и неразмеченные данные. Он был разработан для решения задач, где получение точных меток трудоёмко и дорого, что характерно для задачи детектирования звуковых событий (SED), где требуется временная разметка. Основная идея алгоритма заключается в создании двух моделей-близнецов: \textit{ученика} (student model) и \textit{учителя} (teacher model), которые совместно обучаются, стабилизируя предсказания на неразмеченных данных.











% \textbf{Архитектура и процесс обучения}. Алгоритм работает по следующей схеме:

% \begin{enumerate}
%     \item \textbf{Инициализация:} Создаются две идентичные по архитектуре нейронные сети: модель-ученик $f(x; \theta)$ с параметрами $\theta$ и модель-учитель $f(x; \theta')$ с параметрами $\theta'$. Изначально $\theta' = \theta$.

%     \item \textbf{Обновление ученика:} На каждом шаге обучения модель-ученик обновляется с помощью стохастического градиентного спуска (SGD) на основе \textbf{комбинированной функции потерь}:
%     \[
%     \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{sup}} + \alpha \mathcal{L}_{\text{unsup}}
%     \]
%     где:
%     \begin{itemize}
%         \item $\mathcal{L}_{\text{sup}}$ --- функция потерь на размеченных данных (например, бинарная кросс-энтропия для SED).
%         \item $\mathcal{L}_{\text{unsup}}$ --- функция \textbf{согласованности (consistency loss)} между предсказаниями ученика и учителя на неразмеченных данных. Чаще всего используется среднеквадратичная ошибка (MSE):
%         \[
%         \mathcal{L}_{\text{unsup}} = \frac{1}{N} \sum_{i=1}^{N} \| f(x_i^{\text{unsup}}; \theta) - f(x_i^{\text{unsup}}; \theta') \|^2
%         \]
%         \item $\alpha$ --- коэффициент, регулирующий вклад потерь согласованности.
%     \end{itemize}

%     \item \textbf{Обновление учителя:} Параметры модели-учителя \textbf{не обновляются с помощью градиентного спуска}. Вместо этого они вычисляются как \textbf{экспоненциально скользящее среднее (Exponential Moving Average, EMA)} параметров ученика на протяжении всего обучения:
%     \[
%     \theta'_t = \beta \cdot \theta'_{t-1} + (1 - \beta) \cdot \theta_t
%     \]
%     где:
%     \begin{itemize}
%         \item $\theta_t$ --- параметры ученика на шаге $t$,
%         \item $\theta'_t$ --- параметры учителя на шаге $t$,
%         \item $\beta \in [0, 1]$ --- коэффициент сглаживания (обычно близкий к 1, например, 0.999).
%     \end{itemize}
% \end{enumerate}

% Таким образом, модель-учитель представляет собой «сглаженную» версию ученика, менее подверженную шуму, возникающему при стохастическом обновлении градиентов.

\begin{figure}[h]
	\centering
	\includegraphics[width=0.9\linewidth]{images/mean_teacher_algo.png}
	\caption{Алгоритм mean-teacher}
	\label{fig:mean_teacher_algo}
\end{figure}

\textbf{Архитектура и процесс обучения}. Алгоритм Mean Teacher работает по схеме, представленной в Алгоритме~\ref{alg:mean_teacher} и на Рис.~\ref{fig:mean_teacher_algo}. Основная идея заключается в поддержании двух моделей-близнецов: ученика, обновляемого градиентным спуском, и учителя, параметры которого являются экспоненциально взвешенным средним параметров ученика.

\begin{algorithm}[t]
    \caption{Алгоритм Mean Teacher}
    \label{alg:mean_teacher}
    \begin{algorithmic}[1]
        \Require{Размеченные данные $\mathcal{D}_L = \{(x_i, y_i)\}_{i=1}^{N_L}$; неразмеченные данные $\mathcal{D}_U = \{x_i\}_{i=1}^{N_U}$; коэффициент согласованности $\alpha$; коэффициент сглаживания $\beta$; число эпох $E$}
        \Ensure{Обученная модель-ученик с параметрами $\theta$}
        
        \State{Инициализировать параметры ученика $\theta$ и учителя $\theta'$ одинаковыми значениями}
        
        \For{$epoch \gets 1$ \textbf{to} $E$}
            \For{each batch $(X_L, Y) \subset \mathcal{D}_L$ и $(X_U) \subset \mathcal{D}_U$}
                \Comment{Прямой проход через ученика}
                \State{$P_L \gets f(X_L; \theta)$ \Comment{Предсказания на размеченных данных}}
                \State{$P_U \gets f(X_U; \theta)$ \Comment{Предсказания на неразмеченных данных}}
                
                \Comment{Прямой проход через учителя}
                \State{$P'_U \gets f(X_U; \theta')$ \Comment{Предсказания учителя на неразмеченных данных}}
                
                \Comment{Вычисление функции потерь}
                \State{$\mathcal{L}_{\text{sup}} \gets \text{BCE}(P_L, Y)$ \Comment{Потеря на размеченных данных}}
                \State{$\mathcal{L}_{\text{unsup}} \gets \frac{1}{|X_U|} \sum_{x \in X_U} \| f(x; \theta) - f(x; \theta') \|^2$ \Comment{Потеря согласованности}}
                \State{$\mathcal{L}_{\text{total}} \gets \mathcal{L}_{\text{sup}} + \alpha \cdot \mathcal{L}_{\text{unsup}}$}
                
                \Comment{Обновление ученика}
                \State{$\nabla \mathcal{L}_{\text{total}} \gets \text{Backward}(\mathcal{L}_{\text{total}})$}
                \State{$\theta \gets \theta - \eta \cdot \nabla \mathcal{L}_{\text{total}}$ \Comment{Градиентный спуск}}
                
                \Comment{Обновление учителя через EMA}
                \State{$\theta' \gets \beta \cdot \theta' + (1 - \beta) \cdot \theta$}
            \EndFor
        \EndFor
        
        \State{\Return{$\theta$}}
    \end{algorithmic}
\end{algorithm}

Алгоритм включает следующие ключевые шаги:

\begin{enumerate}
    \item \textbf{Инициализация:} Создаются две идентичные по архитектуре нейронные сети: модель-ученик $f(x; \theta)$ с параметрами $\theta$ и модель-учитель $f(x; \theta')$ с параметрами $\theta'$. Изначально $\theta' = \theta$.

    \item \textbf{Обновление ученика:} На каждом шаге обучения модель-ученик обновляется с помощью стохастического градиентного спуска (SGD) на основе \textbf{комбинированной функции потерь}:
    \[
    \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{sup}} + \alpha \mathcal{L}_{\text{unsup}},
    \]
    где:
    \begin{itemize}
        \item $\mathcal{L}_{\text{sup}}$ --- функция потерь на размеченных данных (например, бинарная кросс-энтропия для SED);
        \item $\mathcal{L}_{\text{unsup}}$ --- функция \textbf{согласованности (consistency loss)} между предсказаниями ученика и учителя на неразмеченных данных. Чаще всего используется среднеквадратичная ошибка (MSE):
        \[
        \mathcal{L}_{\text{unsup}} = \frac{1}{N} \sum_{i=1}^{N} \| f(x_i^{\text{unsup}}; \theta) - f(x_i^{\text{unsup}}; \theta') \|^2;
        \]
        \item $\alpha$ --- коэффициент, регулирующий вклад потерь согласованности.
    \end{itemize}

    \item \textbf{Обновление учителя:} Параметры модели-учителя \textbf{не обновляются с помощью градиентного спуска}. Вместо этого они вычисляются как \textbf{экспоненциально скользящее среднее (Exponential Moving Average, EMA)} параметров ученика на протяжении всего обучения:
    \[
    \theta'_t = \beta \cdot \theta'_{t-1} + (1 - \beta) \cdot \theta_t,
    \]
    где:
    \begin{itemize}
        \item $\theta_t$ --- параметры ученика на шаге $t$;
        \item $\theta'_t$ --- параметры учителя на шаге $t$;
        \item $\beta \in [0, 1]$ --- коэффициент сглаживания (обычно близкий к 1, например, 0.999).
    \end{itemize}
\end{enumerate}

Таким образом, модель-учитель представляет собой «сглаженную» версию ученика, менее подверженную шуму, возникающему при стохастическом обновлении градиентов.













\textbf{Ключевые особенности и преимущества}.

\begin{itemize}
    \item \textbf{Стабилизация предсказаний:} EMA-усреднение делает выходы учителя более устойчивыми к шуму во входных данных (например, небольшим аугментациям) и внутреннему шуму обучения (вариативности градиентов), что выступает в роли мощного регуляризатора.

    \item \textbf{Консистентность на неразмеченных данных:} Минимизация $\mathcal{L}_{\text{unsup}}$ заставляет модель выдавать схожие предсказания для слегка искажённых версий одного и того же неразмеченного примера, что соответствует принципу \textbf{инвариантности} и способствует лучшему обобщению.

    \item \textbf{Отсутствие конфликта целей:} В отличие от некоторых методов псевдоразметки, учитель не является застывшей копией прошлого состояния ученика, а плавно эволюционирует вместе с ним. Это позволяет избежать конфликта между целями обучения на размеченных данных и целями, вытекающими из псевдометок.
\end{itemize}

\textbf{Применение в задаче SED}. В контексте задачи DCASE Task 4 (SED) алгоритм Mean Teacher является стандартом \textit{de facto}. Его применение обусловлено спецификой данных:
\begin{itemize}
    \item Наличие \textbf{слаборазмеченных данных} (только наличие/отсутствие события в клипе) и \textbf{неразмеченных данных}. Mean Teacher позволяет «усилить» информацию из этих данных через механизм согласованности, улучшая качество временной локализации.
    \item Устойчивость к \textbf{аугментациям аудио}, которые широко применяются в SED (спекральная маскировка, смещение по времени, добавление шума). Предсказания учителя на аугментированных данных служат стабильной целью для ученика.
    \item Эффективность для \textbf{архитектур CRNN}, где модель учителя помогает сглаживать предсказания рекуррентных слоев во времени, приводя к более точным и связным временным сегментам событий.
\end{itemize}

В итоге, алгоритм Mean Teacher решает одну из ключевых проблем SED --- нехватку детально размеченных данных --- за счёт элегантного механизма самообучения, основанного на согласованности и стабильности модели, что делает его незаменимым инструментом в арсенале современных методов аудиоаналитики.












\section{Классические алгоритмы многозадачного обучения} \label{sec:classic_mtl_algos}

Методология многозадачного обучения (MTL) в значительной степени определяется двумя взаимосвязанными аспектами: \textit{архитектурой модели} (стратегией разделения параметров) и \textit{алгоритмом её оптимизации} (стратегией обновления весов). Для компактных моделей, работающих в условиях ограниченной ёмкости, выбор этих стратегий становится критически важным, так как напрямую влияет на баланс между позитивным трансфером знаний и негативной интерференцией задач.

\subsection{Soft Parameter Sharing (SoftMTL): классический подход с совместной оптимизацией}
\label{subsec:soft_mtl}

Классический подход, часто называемый \textbf{Soft Parameter Sharing} или \textbf{SoftMTL}, реализует схему «общий кодировщик – специализированные декодеры». Его алгоритм можно описать следующим образом:

1.  \textbf{Архитектура:} Модель состоит из общего (shared) кодировщика (encoder) $E_{\theta_E}$, который принимает на вход данные от всех задач (например, спектрограммы аудио) и преобразует их в последовательность универсальных контекстуальных эмбеддингов $H = E_{\theta_E}(X)$. Далее, каждый эмбеддинг $h_t \in H$ подаётся на вход независимых (task-specific) декодеров $D_{\theta_i}$, каждый из которых отвечает за свою задачу $i$ и проецирует общее представление в пространство решений: $Y_i = D_{\theta_i}(H)$.

2.  \textbf{Оптимизация:} Обучение модели осуществляется путём минимизации взвешенной суммы функций потерь для каждой задачи:
    \[
    \mathcal{L}_{\text{total}}(\theta_E, \{\theta_i\}) = \sum_{i=1}^{T} \lambda_i \cdot \mathcal{L}_i(\theta_E, \theta_i),
    \]
    где $\mathcal{L}_i$ – функция потерь для $i$-й задачи (например, кросс-энтропия для классификации), $\lambda_i \geq 0$ – заранее заданный гиперпараметр, определяющий относительную важность задачи, а $T$ – общее количество задач. Градиенты от всех задач \textit{суммируются} и применяются для одновременного обновления как параметров общего кодировщика $\theta_E$, так и параметров специализированных декодеров $\theta_i$.

Главное преимущество SoftMTL заключается в его \textbf{простоте реализации} и \textbf{естественности}: модель обучается «видеть» все задачи одновременно, что теоретически должно способствовать выработке максимально общих и информативных признаков в кодировщике. Однако этот подход имеет фундаментальный недостаток, особенно заметный для компактных сетей или слабо коррелированных задач. Поскольку градиенты от разных задач \textit{линейно комбинируются}, они могут вступать в \textbf{конфликт (gradient interference)}. В условиях ограниченной ёмкости сети общий кодировщик может не обладать достаточной выразительной силой, чтобы одновременно удовлетворить разнонаправленные градиентные сигналы от конфликтующих задач. Это часто приводит к сходимости в \textbf{субоптимальные точки (локальные минимумы)}, где производительность на всех или некоторых задачах существенно ниже потенциально достижимой. Подбор коэффициентов $\lambda_i$ в такой ситуации становится нетривиальной мета-задачей, требующей значительных вычислительных ресурсов для перебора.

\subsection{Hard Parameter Sharing с поочерёдным обучением (HardMTL)}
\label{subsec:hard_mtl_alternating}

Альтернативной стратегией, призванной смягчить проблему конфликта градиентов, является подход, который можно обозначить как \textbf{Hard Parameter Sharing с поочерёдным обучением} (иногда неформально называемый HardMTL). В этом случае архитектура модели остаётся прежней (общий кодировщик и специализированные декодеры), но кардинально меняется процедура оптимизации.

1.  \textbf{Архитектура:} Аналогична SoftMTL: $E_{\theta_E}$, $\{D_{\theta_i}\}_{i=1}^T$.

2.  \textbf{Оптимизация:} Вместо совместного обновления всех параметров на каждом шаге, обучение проводится \textbf{поочерёдно (alternating optimization)}. На практике это часто реализуется как циклическое переключение между задачами на уровне мини-батчей. Например, на чётных шагах (или для чётных мини-батчей) выбираются данные первой задачи, вычисляется градиент $\nabla \mathcal{L}_1(\theta_E, \theta_1)$ и обновляются \textbf{только параметры общего кодировщика $\theta_E$ и декодера первой задачи $\theta_1$}. На нечётных шагах процесс повторяется для второй задачи: обновляются $\theta_E$ и $\theta_2$ на основе $\nabla \mathcal{L}_2(\theta_E, \theta_2)$.

Такой подход имеет интуитивное обоснование: он \textbf{изолирует градиенты} задач во времени, предотвращая их мгновенную интерференцию в точке обновления. Это может быть особенно полезно на начальных этапах обучения, когда представления в кодировщике ещё нестабильны. Однако у метода также есть существенные ограничения. Во-первых, он нарушает предположение о совместной оптимизации и может приводить к \textbf{нестабильности обучения}, так как кодировщик постоянно «дёргается» между различными целевыми функциями. Во-вторых, возникает проблема \textbf{катастрофического забывания (catastrophic forgetting)}: обновление кодировщика под вторую задачу может частично разрушить полезные для первой задачи признаки, усвоенные на предыдущем шаге. В-третьих, стратегия требует тонкой настройки режима переключений между задачами и может быть неэффективной для большего числа задач ($T > 2$).



















\section{Алгоритмы обучения многозадачной нейронной сети на основе переиспользования данных при применении алгоритма mean-teacher} \label{sec:proposed_mtl_train_algos}

На основе анализа классических парадигм SoftMTL и HardMTL, а также принципов полуконтролируемого обучения, в работе предлагаются два новых алгоритма, направленных на повышение эффективности обучения компактных многозадачных моделей. Эти алгоритмы решают проблему ограниченного использования данных и управляют интерференцией задач, используя механизмы дистилляции знаний и стратегической фиксации параметров.









% \subsection{Cross-Hard MTL (CrossMTL): алгоритм кросс-задачной дистилляции}
% \label{subsec:cross_hard_mtl}

% Идея алгоритма \textbf{Cross-Hard MTL (CrossMTL)} инспирирована успехами метода Mean Teacher в задачах с частичной разметкой. Ключевое наблюдение заключается в том, что в классических подходах SoftMTL и HardMTL данные от одной задачи никак не используются для информирования модели при обучении на другой задаче, поскольку для них отсутствует соответствующая целевая разметка. CrossMTL преодолевает это ограничение, вводя механизм кросс-задачной дистилляции знаний (cross-task knowledge distillation).

% \begin{enumerate}
%     \item \textbf{Архитектура и состояния модели:} Вводится два состояния одной многозадачной модели:
%     \begin{itemize}
%         \item \textbf{Модель-студент} (Student) $f_S$ с параметрами $\theta_S$ — основная обучаемая модель.
%         \item \textbf{Модель-учитель} (Teacher) $f_T$ с параметрами $\theta_T$ — стабилизированная копия студента, параметры которой являются экспоненциально взвешенным средним (Exponential Moving Average, EMA) параметров студента в процессе обучения: $\theta_T^{(t)} = \beta \theta_T^{(t-1)} + (1-\beta) \theta_S^{(t)}$, где $\beta$ — коэффициент сглаживания (близкий к 1).
%     \end{itemize}
%     Обе модели имеют идентичную архитектуру: общий кодировщик $E$ и набор специализированных декодеров $\{D_i\}$ для $T$ задач.

%     \item \textbf{Механизм кросс-дистилляции:} На каждом шаге обучения, когда обрабатывается мини-батч данных $\mathcal{B}_i$ для задачи $i$, помимо вычисления стандартной функции потерь $\mathcal{L}_{\text{sup}}^i$ (например, кросс-энтропии), вводится дополнительный член потерь \textbf{кросс-задачной согласованности}:
%     \[
%     \mathcal{L}_{\text{cross}}^i = \frac{1}{|\mathcal{B}_i|} \sum_{x \in \mathcal{B}_i} \| D_j^S(E^S(x)) - D_j^T(E^T(x)) \|^2, \quad \text{для некоторого } j \neq i.
%     \]
%     Здесь $D_j^S$ и $D_j^T$ — декодеры задачи $j$ в модели-студенте и модели-учителе соответственно. Другими словами, данные задачи $i$ пропускаются через \textit{декордер другой задачи $j$} как в студенте, так и в учителе, и минимизируется расхождение их выходов.

%     \item \textbf{Общая функция потерь:} Полная функция потерь для задачи $i$ становится комбинированной:
%     \[
%     \mathcal{L}_{\text{total}}^i = \mathcal{L}_{\text{sup}}^i + \lambda \cdot \mathcal{L}_{\text{cross}}^i,
%     \]
%     где $\lambda$ — гиперпараметр, регулирующий силу эффекта дистилляции.

%     \item \textbf{Обоснование и ожидаемый эффект:} Данный подход решает две проблемы:
%     \begin{itemize}
%         \item \textbf{Расширение эффективного обучающего множества:} Данные одной задачи косвенно используются для регуляризации и улучшения представлений, связанных с другой задачей, за счёт принуждения модели к согласованности через стабильного «учителя».
%         \item \textbf{Стимулирование синергии:} Алгоритм поощряет формирование в общем кодировщике таких признаков, которые полезны не только для непосредственной целевой задачи на данном батче, но и приводят к стабильным (согласно учителю) предсказаниям для других задач. Это может усиливать позитивный трансфер между синергичными задачами.
%     \end{itemize}
%     Гипотеза заключается в том, что CrossMTL позволит достичь более высокой общей точности по сравнению с классическими методами, особенно в условиях ограниченного размера модели, за счёт более плотного использования данных и целенаправленного создания взаимно-информативных внутренних представлений.
% \end{enumerate}

% \subsection{Sequential Freeze MTL (FreezeMTL): алгоритм последовательного обучения с заморозкой}
% \label{subsec:freeze_mtl}

% Второй предлагаемый алгоритм, \textbf{Sequential Freeze MTL (FreezeMTL)}, исследует предельный случай последовательного (а не поочерёдного) обучения с целью полного устранения интерференции градиентов на этапе усвоения новых задач. Этот подход напрямую борется с феноменом \textbf{катастрофического забывания} (catastrophic forgetting), который делает наивное последовательное обучение в многозадачном контексте невозможным.

% \begin{enumerate}
%     \item \textbf{Процедура обучения:} Алгоритм состоит из двух чётко разделённых фаз.
%     \begin{enumerate}
%         \item \textbf{Фаза 1. Обучение на задаче-источнике:} Модель (общий кодировщик $E$ и декодер для задачи $A$, $D_A$) обучается на данных первой выбранной задачи $A$ до сходимости. Получаются оптимизированные параметры $\theta_E^A$ и $\theta_{D_A}$.
%         \item \textbf{Фаза 2. Адаптация к задаче-приёмнику:} Параметры обученного кодировщика $\theta_E^A$ \textbf{замораживаются} (фиксируются, перестают быть обучаемыми). Инициализируется и обучается \textbf{только} декодер для новой задачи $B$, $D_B$, в то время как кодировщик работает в режиме инференса, преобразуя входные данные в эмбеддинги с помощью зафиксированных весов $\theta_E^A$.
%     \end{enumerate}
%     Таким образом, итоговая многозадачная модель использует общий кодировщик, «заточенный» под задачу $A$, и два независимых декодера: обученный ранее $D_A$ и дообученный на втором этапе $D_B$.

%     \item \textbf{Ключевые исследовательские вопросы:} Данная методология порождает несколько фундаментальных вопросов, требующих экспериментального изучения:
%     \begin{enumerate}
%         \item \textbf{Выбор задачи-источника:} Как выбор первичной задачи ($A$) влияет на конечную производительность как на ней самой, так и на адаптивной задаче ($B$)? Интуитивно, если задача $A$ является более общей или сложной (например, SED, требующая детального анализа и локализации событий), то её кодировщик может извлечь более богатые и универсальные признаки. Эти признаки, гипотетически, будут содержать полезную информацию и для решения задачи $B$ (например, ASC), что может привести к лучшим или сопоставимым результатам на обеих задачах по сравнению с обратным порядком. Напротив, если кодировщик обучен на слишком узкой задаче (например, бинарная классификация), его признаки могут оказаться недостаточными для решения более сложной задачи-приёмника.
%         \item \textbf{Асимметрия и синергия:} FreezeMTL создаёт асимметричную взаимосвязь между задачами. Задача $B$ вынуждена «строиться» на представлениях задачи $A$, в то время как обратного влияния нет. Это позволяет изучать направленный трансфер знаний и выявлять пары задач, где такая асимметрия выгодна. Для задач с высокой синергией можно ожидать, что последовательность $SED \rightarrow ASC$ окажется более эффективной, чем $ASC \rightarrow SED$.
%         \item \textbf{Инвариантность признаков:} Насколько эмбеддинги, сформированные для решения задачи $A$, инвариантны или, наоборот, чувствительны к характеристикам, критически важным для задачи $B$? Ответ на этот вопрос лежит в основе понимания потенциала трансфера между конкретными аудиозадачами.
%     \end{enumerate}
% \end{enumerate}

% \begin{figure}[h]
% 	\centering
% 	\includegraphics[width=0.7\linewidth]{images/mtl_algos.drawio.png}
% 	\caption{Алгоритмы обучения многозадачных нейронных сетей: (a) SoftMTL, (b) HardMTL,
% (c) CrossMTL, (d) FreezeMTL}
% 	\label{fig:mtl_train_algos}
% \end{figure}

% Оба предложенных алгоритма, CrossMTL и FreezeMTL, представляют собой попытку выйти за рамки классической схемы совместной или поочерёдной оптимизации. CrossMTL фокусируется на увеличении информационной отдачи от данных через кросс-дистилляцию, в то время как FreezeMTL предлагает детерминированный, управляемый подход к последовательному накоплению компетенций в модели, полностью исключающий интерференцию на этапе адаптации. Их сравнительный анализ позволит выработать рекомендации по выбору стратегии обучения в зависимости от степени синергии между целевыми задачами и доступных вычислительных ресурсов (cм. Рис.~\ref{fig:mtl_train_algos}).

\subsection{Cross-Hard MTL (CrossMTL): алгоритм кросс-задачной дистилляции}
\label{subsec:cross_hard_mtl}

Идея алгоритма \textbf{Cross-Hard MTL (CrossMTL)} инспирирована успехами метода Mean Teacher в задачах с частичной разметкой. Ключевое наблюдение заключается в том, что в классических подходах SoftMTL и HardMTL данные от одной задачи никак не используются для информирования модели при обучении на другой задаче, поскольку для них отсутствует соответствующая целевая разметка. CrossMTL преодолевает это ограничение, вводя механизм кросс-задачной дистилляции знаний (cross-task knowledge distillation). Формальное описание алгоритма представлено в Алгоритме~\ref{alg:crossmtl}.

\begin{algorithm}[t]
    \caption{Cross-Hard MTL}
    \label{alg:crossmtl}
    \begin{algorithmic}[1]
        \Require{Выборки $\{\mathcal{D}_i\}_{i=1}^{T}$; коэф. сглаживания $\beta$; коэф. дистилляции $\lambda$}
        \Ensure{Обученная модель-студент $\theta_S$}
        \State{$\theta_S \gets \text{init}()$, $\theta_T \gets \theta_S$}
        \For{$epoch \gets 1$ to $E$}
            \For{$i \gets 1$ to $T$}
                \For{batch $\mathcal{B}_i \subset \mathcal{D}_i$}
                    \State{$P_i^S \gets D_i^S(E^S(\mathcal{B}_i))$}
                    \State{$P_i^T \gets D_i^T(E^T(\mathcal{B}_i))$}
                    \State{$\mathcal{L}_{\text{cross}} \gets 0$}
                    \For{$j \neq i$}
                        \State{$\mathcal{L}_{\text{cross}} \gets \mathcal{L}_{\text{cross}} + \|D_j^S(E^S(\mathcal{B}_i)) - D_j^T(E^T(\mathcal{B}_i))\|^2$}
                    \EndFor
                    \State{$\mathcal{L}_{\text{total}} \gets \text{BCE}(P_i^S, Y_i) + \lambda \mathcal{L}_{\text{cross}}$}
                    \State{$\theta_S \gets \theta_S - \eta \nabla \mathcal{L}_{\text{total}}$}
                    \State{$\theta_T \gets \beta \theta_T + (1-\beta) \theta_S$}
                \EndFor
            \EndFor
        \EndFor
        \State{\Return{$\theta_S$}}
    \end{algorithmic}
\end{algorithm}

Ключевые компоненты алгоритма:

\begin{enumerate}
    \item \textbf{Архитектура и состояния модели:} Вводится два состояния одной многозадачной модели: \textit{студент} $f_S$ с параметрами $\theta_S$ и \textit{учитель} $f_T$ с параметрами $\theta_T$, обновляемыми как EMA: $\theta_T^{(t)} = \beta \theta_T^{(t-1)} + (1-\beta) \theta_S^{(t)}$. Обе модели имеют идентичную архитектуру: общий кодировщик $E$ и набор декодеров $\{D_i\}$.

    \item \textbf{Механизм кросс-дистилляции:} На каждом шаге для батча $\mathcal{B}_i$ задачи $i$ вычисляется член кросс-задачной согласованности:
    \[
    \mathcal{L}_{\text{cross}}^i = \frac{1}{|\mathcal{B}_i|} \sum_{x \in \mathcal{B}_i} \| D_j^S(E^S(x)) - D_j^T(E^T(x)) \|^2, \quad j \neq i.
    \]

    \item \textbf{Общая функция потерь:} $\mathcal{L}_{\text{total}}^i = \mathcal{L}_{\text{sup}}^i + \lambda \cdot \mathcal{L}_{\text{cross}}^i$, где $\lambda$ регулирует силу дистилляции.
\end{enumerate}

\textbf{Обоснование:} Подход расширяет эффективное обучающее множество за счёт косвенного использования данных одной задачи для регуляризации другой и стимулирует формирование в кодировщике признаков, полезных для нескольких задач, усиливая позитивный трансфер.

\subsection{Sequential Freeze MTL (FreezeMTL): алгоритм последовательного обучения с заморозкой}
\label{subsec:freeze_mtl}

Второй предлагаемый алгоритм, \textbf{Sequential Freeze MTL (FreezeMTL)}, исследует предельный случай последовательного обучения с целью полного устранения интерференции градиентов на этапе усвоения новых задач. Этот подход напрямую борется с \textbf{катастрофическим забыванием}. Формальное описание представлено в Алгоритме~\ref{alg:freezemtl}.

\begin{algorithm}[t]
    \caption{Sequential Freeze MTL}
    \label{alg:freezemtl}
    \begin{algorithmic}[1]
        \Require{Выборки $\mathcal{D}_A$, $\mathcal{D}_B$ для задач $A$ и $B$}
        \Ensure{Обученная модель с замороженным кодировщиком}
        \Comment{Фаза 1: Обучение на задаче-источнике}
        \State{Инициализировать $E$, $D_A$}
        \For{$epoch \gets 1$ to $E_A$}
            \For{batch $(X, Y_A) \subset \mathcal{D}_A$}
                \State{$P_A \gets D_A(E(X))$}
                \State{$\mathcal{L}_A \gets \text{BCE}(P_A, Y_A)$}
                \State{Обновить $E$ и $D_A$}
            \EndFor
        \EndFor
        \Comment{Фаза 2: Адаптация к задаче-приёмнику}
        \State{Заморозить $E$}
        \State{Инициализировать $D_B$}
        \For{$epoch \gets 1$ to $E_B$}
            \For{batch $(X, Y_B) \subset \mathcal{D}_B$}
                \State{$P_B \gets D_B(E(X))$}
                \State{$\mathcal{L}_B \gets \text{BCE}(P_B, Y_B)$}
                \State{Обновить \textbf{только} $D_B$}
            \EndFor
        \EndFor
        \State{\Return{$E$, $D_A$, $D_B$}}
    \end{algorithmic}
\end{algorithm}

Процедура обучения включает две фазы:
\begin{enumerate}
    \item \textbf{Фаза 1. Обучение на задаче-источнике:} Модель ($E$ и $D_A$) обучается на задаче $A$ до сходимости.
    \item \textbf{Фаза 2. Адаптация к задаче-приёмнику:} Параметры $E$ замораживаются. Обучается \textbf{только} декодер $D_B$ для задачи $B$.
\end{enumerate}

Итоговая модель использует кодировщик, «заточенный» под задачу $A$, и два независимых декодера: $D_A$ и $D_B$.

\textbf{Ключевые исследовательские вопросы:}
\begin{itemize}
    \item \textbf{Выбор задачи-источника:} Обучение на более сложной задаче (SED) может дать более универсальные признаки, полезные для более простой задачи (ASC).
    \item \textbf{Асимметрия и синергия:} FreezeMTL создаёт асимметричную связь: задача $B$ строится на представлениях $A$ без обратного влияния. Последовательность $SED \rightarrow ASC$ ожидается более эффективной.
    \item \textbf{Инвариантность признаков:} Насколько признаки, сформированные для $A$, пригодны для $B$?
\end{itemize}

\begin{figure}[h]
	\centering
	\includegraphics[width=0.7\linewidth]{images/mtl_algos.drawio.png}
	\caption{Алгоритмы обучения многозадачных нейронных сетей: (a) SoftMTL, (b) HardMTL,
(c) CrossMTL, (d) FreezeMTL}
	\label{fig:mtl_train_algos}
\end{figure}

Оба предложенных алгоритма выходят за рамки классической схемы совместной или поочерёдной оптимизации. CrossMTL увеличивает информационную отдачу от данных через кросс-дистилляцию, а FreezeMTL предлагает детерминированный подход к последовательному накоплению компетенций, исключающий интерференцию на этапе адаптации. Их сравнительный анализ позволит выработать рекомендации по выбору стратегии обучения (см. Рис.~\ref{fig:mtl_train_algos}).

















\section{Экспериментальные оценки алгоритмов многозадачного обучения} \label{sec:mtl_train_algos_exps}

В данном разделе представлены результаты сравнительного экспериментального исследования различных алгоритмов многозадачного обучения, применённых к совместному решению задач классификации акустических сцен (ASC, DCASE Task 1) и детектирования звуковых событий (SED, DCASE Task 4).

\textbf{Данные.} Для эксперимента использовались официальные датасеты задач DCASE 2023. Для задачи ASC был использован корпус, содержащий 38,8 часов обучающих и 8,2 часов валидационных записей с равномерным распределением по 10 классам акустических сцен. Для задачи SED использовался комплексный корпус, включающий: 9,6 часов данных с полной временной разметкой, 4,4 часа слаборазмеченных данных (только наличие событий), 40 часов неразмеченных данных, 27,8 часов синтетических данных, сгенерированных с помощью Scaper, и 3,3 часа валидационных данных. Все аудиозаписи были преобразованы в 128-канальные лог-мел-спектрограммы с частотой дискретизации 16 кГц, длиной окна Ханна 128 мс и шагом 10 мс. На этапе обучения применялась аугментация в виде маскирования (SpecAugment) с вероятностью обнуления 15\% полос по временной и частотной осям.

\textbf{Архитектура и обучение.} Базовая архитектура представляет собой компактную CNN-кодировщик, общий для обеих задач, и два независимых декодера: линейный слой для ASC и двунаправленный GRU-слой для SED. Общее количество параметров модели составляет 633,5K. (см. табл. \ref{tab:mtl_results}). Обучение проводилось с использованием оптимизатора AdamW (learning rate = $10^{-3}$, $\beta_1=0.9$, $\beta_2=0.999$). График изменения learning rate включал линейный прогрев в течение первых 10\% итераций с последующим косинусным затуханием до нуля.

\textbf{Метрики и сравниваемые алгоритмы.} Для оценки использовались метрики задач-оригиналов: accuracy для ASC и Event-Based F1-score для SED. Исследовались следующие алгоритмы обучения:
\begin{itemize}[noitemsep, topsep=2pt]
    \item \textbf{SoftMTL}: Классический подход с минимизацией среднего арифметического лоссов двух задач на каждом шаге.
    \item \textbf{HardMTL}: Поочерёдное обновление параметров на батчах от разных задач.
    \item \textbf{CrossSoftMTL / CrossHardMTL}: Комбинации базовых алгоритмов SoftMTL/HardMTL с предложенным алгоритмом кросс-задачной дистилляции (CrossMTL), описанным в разделе \ref{subsec:cross_hard_mtl}.
    \item \textbf{FreezeMTL}: Предложенный алгоритм последовательного обучения с заморозкой (раздел \ref{subsec:freeze_mtl}) в двух вариантах: $(SED, ASC)$ и $(ASC, SED)$, где в скобках указан порядок обучения задач.
\end{itemize}

\subsection{Анализ результатов}
\label{subsec:mtl_results_analysis}

Результаты эксперимента представлены в таблице \ref{tab:mtl_results}.

\begin{table}[h]
\centering
\caption{Результаты обучения многозадачной модели различными алгоритмами}
\label{tab:mtl_results}
\begin{tabular}{|l|cccc|}
\hline
\textbf{Алгоритм обучения} & \textbf{ASC} & \textbf{SED} & \textbf{Размер, K} & \textbf{MACs (M)} \\
\hline
ASC baseline 2023 (отдельная) & 42.90 & -- & 65.0 & 29.0 \\
ASC SOTA (CP-Mobile) & 57.00 & -- & 61.0 & 29.0 \\
SED baseline 2023 (отдельная) & -- & 43.30 & 1000.0 & 93.0 \\
SED SOTA (FDY-LKA) & -- & 58.30 & 9000.0 & 7000.0 \\
\hline
SoftMTL & 37.59 & 39.08 & 633.5 & 43.2 \\
HardMTL & \textbf{40.92} & 39.05 & 633.5 & 43.2 \\
CrossSoftMTL & 36.64 & 39.03 & 633.5 & 43.2 \\
CrossHardMTL & 42.30 & 39.96 & 633.5 & 43.2 \\
FreezeMTL (ASC $\rightarrow$ SED) & 51.29 & 30.74 & 633.5 & 43.2 \\
FreezeMTL (SED $\rightarrow$ ASC) & 42.44 & \textbf{45.86} & 633.5 & 43.2 \\
\hline
\end{tabular}
\end{table}

\begin{enumerate}
    \item \textbf{Сравнение SoftMTL и HardMTL.} Наивный подход SoftMTL демонстрирует наихудший результат по ASC (37.59\%) и близкий к HardMTL результат по SED. HardMTL показывает значительный прирост в точности ASC (40.92\%) при сохранении точности SED, что подтверждает гипотезу о наличии \textit{градиентного конфликта} между задачами, который частично устраняется их временным разделением при обучении.

    \item \textbf{Влияние кросс-дистилляции (CrossMTL).} Интеграция механизма кросс-дистилляции в HardMTL (алгоритм CrossHardMTL) приводит к дополнительному улучшению точности по обеим задачам (42.30\% ASC, 39.96\% SED), что подтверждает гипотезу о положительном эффекте использования данных одной задачи для регуляризации обучения другой через стабилизированного «учителя». При этом, добавление CrossMTL к SoftMTL (CrossSoftMTL) не даёт преимуществ, что может объясняться усилением градиентного конфликта из-за одновременного учёта кросс-задачной согласованности и совместного обновления весов.

    \item \textbf{Анализ алгоритма FreezeMTL.} Результаты FreezeMTL ярко демонстрируют асимметричный характер трансфера знаний между задачами. Когда кодировщик обучается сначала на более простой задаче ASC, а затем фиксируется для обучения декодера SED (вариант $ASC \rightarrow SED$), наблюдается катастрофическое падение точности SED (30.74\%) при относительно высокой точности ASC (51.29\%). Это указывает на то, что признаки, извлечённые для глобальной классификации сцен, являются \textit{недостаточными} для решения задачи детальной временной локализации событий.

    Обратный порядок обучения ($SED \rightarrow ASC$) приводит к качественно иному результату: модель демонстрирует рекордную для многозадачной постановки точность SED (45.86\%), превосходящую даже отдельный SED baseline 2023 года (43.30\%), и высокую точность ASC (42.44\%), близкую к отдельному ASC baseline (42.90\%). Этот результат является ключевым и подтверждает гипотезу о том, что \textit{кодировщик, обученный на более сложной и информационно насыщенной задаче SED, извлекает более универсальные и богатые признаки}. Эти признаки оказываются пригодными как для локализации событий, так и для классификации глобального контекста сцены, что обеспечивает мощный позитивный трансфер на задачу ASC.
\end{enumerate}

Экспериментальное исследование позволило сделать следующие выводы:

\begin{enumerate}

    \item 
    Классический SoftMTL неэффективен для совместного обучения конфликтующих задач ASC и SED в компактной модели.

    \item
    Стратегия поочерёдного обновления (HardMTL) и, в особенности, её комбинация с кросс-задачной дистилляцией (CrossHardMTL) смягчают градиентный конфликт и улучшают результаты.

    \item
    Алгоритм FreezeMTL в конфигурации $SED \rightarrow ASC$ доказал свою исключительную эффективность, продемонстрировав синергичный эффект: точность на целевой задаче SED не только не деградирует, но и превосходит baseline, в то время как на вспомогательной задаче ASC достигается точность, близкая к уровню специализированной модели. Это указывает на возможность построения компактной многозадачной модели, где сложная задача выступает в роли «учителя» для более простой.

    \item
    Полученная модель FreezeMTL ($SED \rightarrow ASC$), обладая 633,5K параметров, обеспечивает выигрыш в параметрической эффективности (на 7.8\% меньше параметров и на 40\% меньше операций, чем ансамбль двух независимых моделей) при одновременном повышении абсолютной точности на обеих задачах по сравнению с базовыми раздельными решениями.
\end{enumerate}











\section{Ограничения алгоритма обучения нейронной сети на основе многозадачного обучения на основе переиспользования данных при применении алгоритма mean-teacher} \label{sec:mean_teacher_mtl_limit}

Предложенные в данной главе алгоритмы многозадачного обучения — Cross-Hard MTL (CrossMTL) и Sequential Freeze MTL (FreezeMTL) — были разработаны и экспериментально валидированы на конкретном наборе задач аудиоаналитики: классификации акустических сцен (ASC, DCASE Task 1) и детектирования звуковых событий (SED, DCASE Task 4). Выбор указанных задач обусловлен их статусом стандартных бенчмарков, наличием общедоступных размеченных датасетов и чётко определённых ресурсных ограничений, что позволяет обеспечить воспроизводимость результатов и корректное сравнение с существующими подходами. Тем не менее, следует отметить, что эффективность предложенных алгоритмов обучения исследована исключительно на данной паре задач, и возможность переноса полученных результатов на другие комбинации задач остаётся открытым вопросом.

Результаты многозадачного обучения существенно зависят от степени синергии между решаемыми задачами. Как показано в работах \cite{standley2020tasks,zamir2018taskonomy}, совместное обучение может как улучшать, так и ухудшать точность отдельных задач в зависимости от того, являются ли задачи синергичными или конфликтующими. В рамках настоящего исследования была установлена асимметрия трансфера между ASC и SED (обучение на SED обеспечивает позитивный трансфер на ASC, тогда как обратный порядок приводит к деградации качества). Однако для других пар задач, например, между биометрическими задачами (определение пола и возраста) или между распознаванием речевых команд и детектированием звуковых событий, характер синергии может оказаться иным, и предложенные алгоритмы могут демонстрировать как лучшие, так и худшие результаты.

Используемые датасеты (DCASE 2023 для ASC и SED) имеют специфическую структуру: для SED обучение проводится на частично размеченных данных с применением алгоритма Mean Teacher, что создаёт специфические условия, в которых была проверена эффективность кросс-задачной дистилляции. Применение предложенных алгоритмов к другим датасетам, отличающимся по объёму, соотношению размеченных и неразмеченных данных, количеству классов и характеру акустических сигналов, может потребовать дополнительной настройки гиперпараметров и не гарантирует сохранения наблюдаемых эффектов.

В работе не исследовались все возможные комбинации задач из области распознавания аудиометаинформации. Хотя в разделе~\ref{intro_tasks} была предложена таксономия задач (характеризация диктора, контекстуальная характеризация и характеризация речевого сигнала), экспериментальная валидация ограничена задачами контекстуальной характеризации (ASC и SED). Перенос предложенных алгоритмов на комбинации задач из других уровней таксономии, например, одновременное обучение определению пола, возраста и распознаванию речевых команд, требует дополнительных исследований.

Обучение и оценка алгоритмов проводились на вычислительных ресурсах, не связанных с реальными встраиваемыми устройствами. Использование GPU-кластеров для обучения и валидации моделей позволяет получить оценку качества предсказаний, но не отражает реальные ограничения по энергопотреблению, задержкам и доступной памяти, характерные для целевых устройств. Таким образом, в работе не предоставляется оценок производительности предложенных алгоритмов на реальных мобильных или встраиваемых платформах.

Наконец, предложенные алгоритмы обучения были протестированы только на архитектуре с общим CNN-кодировщиком и специализированными декодерами (линейным для ASC и двунаправленным GRU для SED). Эффективность CrossMTL и FreezeMTL при использовании других архитектурных решений, таких как трансформеры или более глубокие свёрточные сети, остаётся неисследованной.

Таким образом, результаты, полученные в главе~\ref{chapt3}, следует интерпретировать с учётом указанных ограничений. Перспективными направлениями для будущих исследований являются: (1) экспериментальная проверка предложенных алгоритмов на более широком наборе задач распознавания аудиометаинформации, включая биометрические задачи и распознавание речевых команд; (2) оценка эффективности алгоритмов на различных архитектурах нейронных сетей; (3) проведение бенчмарков на реальных встраиваемых устройствах для оценки практической применимости; (4) исследование влияния выбора задачи-источника в алгоритме FreezeMTL для различных комбинаций задач с целью выявления универсальных закономерностей асимметричного трансфера знаний.














\section*{Выводы по главе~\ref{chapt3}} \label{intro_conclusions}
\addcontentsline{toc}{section}{\protect\numberline{}Выводы по главе~\ref{chapt3}}

Задача распознавания аудиометаинформации в звуке представляет значительный научный и практический интерес. Несмотря на существование высокоточных решений на основе масштабных нейронных сетей, их ресурсные требования делают их неприменимыми для низкоресурсных устройств. Данная проблема является ключевой в исследованиях, представленных на конференции DCASE Workshop, где в качестве бенчмарков выступают задачи классификации акустических сцен (ASC) и детектирования звуковых событий (SED).

В рамках настоящей работы была разработана и исследована компактная многозадачная архитектура, состоящая из \textbf{633,5 тысяч параметров} и требующая \textbf{43,2 млн операций (MACs)} для обработки одной секунды аудио. Данное решение демонстрирует значительный выигрыш в эффективности, используя на \textbf{7,8\% меньше параметров} и на \textbf{40\% меньше вычислительных операций} по сравнению с ансамблем двух независимых специализированных моделей.

Проведено сравнительное исследование алгоритмов многозадачного обучения. Помимо классических подходов SoftMTL и HardMTL, предложены и протестированы их модификации, интегрирующие механизм кросс-задачной дистилляции (CrossSoftMTL и CrossHardMTL). Наибольшую эффективность показал алгоритм последовательного обучения с заморозкой (FreezeMTL), представляющий собой предельный случай HardMTL. Данный алгоритм, при котором модель сначала обучается на задаче SED, а её кодировщик затем фиксируется для дообучения декодера ASC, позволил достичь синергетического эффекта. Итоговая модель обеспечивает точность классификации акустических сцен на уровне \textbf{42,44\%} (отставание от базового специализированного решения всего \textbf{0,46\%}) и одновременно детектирует звуковые события с точностью \textbf{45,86\%}, что превосходит соответствующий базовый показатель на \textbf{2,56\%}.








% \section{Таблица обыкновенная} \label{sect3_1}

% Так размещается таблица:

% \begin{table} [htbp]
%   \centering
%   \parbox{15cm}{%
%       \caption{Название таблицы}\label{Ts0Sib}%
%   }
% %  \begin{center}
%   \begin{tabular}{| p{3cm} || p{3cm} | p{3cm} | p{4cm}l |}
%   \hline
%   \hline
%   Месяц   & \centering $T_{min}$, К & \centering $T_{max}$, К &\centering  $(T_{max} - T_{min})$, К & \\
%   \hline
%   Декабрь &\centering  253.575   &\centering  257.778    &\centering      4.203  &   \\
%   Январь  &\centering  262.431   &\centering  263.214    &\centering      0.783  &   \\
%   Февраль &\centering  261.184   &\centering  260.381    &\centering     $-$0.803  &   \\
%   \hline
%   \hline
%   \end{tabular}
% %  \end{center}
% \end{table}

% \begin{table} [htbp]% Пример записи таблицы с номером, но без отображаемого наименования
% 	\centering
% 	\parbox{9cm}{% чтобы лучше смотрелось, подбирается самостоятельно
%         \captionsetup{format=tablenocaption}% должен стоять до самого caption
%         \caption{}%
%         \label{tbl:test1}%
%     	\begin{tabular}{ | c | c | c | c |}
%     	\hline
%     	Оконная функция	& ${2N}$ & ${4N}$	& ${8N}$	\\ \hline
%     	Прямоугольное 	& 8.72 	 & 8.77		& 8.77		\\ \hline
%     	Ханна		& 7.96 	 & 7.93		& 7.93		\\ \hline
%     	Хэмминга	& 8.72 	 & 8.77		& 8.77		\\ \hline
%     	Блэкмана	& 8.72 	 & 8.77		& 8.77		\\ \hline
%     	\end{tabular}%
% 	}
% \end{table}

% Таблица \ref{tbl:test2} "--- пример таблицы, оформленной в~классическом книжном варианте или~очень близко к~нему. \mbox{ГОСТу} по~сути не~противоречит. Можно ещё~улучшить представление, с~помощью пакета \verb|siunitx| или~подобного.

% \begin{table} [htbp]%
%     \centering
% 	\caption{Наименование таблицы, очень длинное наименование таблицы, чтобы посмотреть как оно будет располагаться на~нескольких строках и~переноситься}%
% 	\label{tbl:test2}% label всегда желательно идти после caption
%     \renewcommand{\arraystretch}{1.5}%% Увеличение расстояния между рядами, для улучшения восприятия.
% 	\begin{tabular}{@{}@{\extracolsep{20pt}}llll@{}} %Вертикальные полосы не используются принципиально, как и лишние горизонтальные (допускается по ГОСТ 2.105 пункт 4.4.5) % @{} позволяет прижиматься к краям
%         \toprule     %%% верхняя линейка
%     	Оконная функция	& ${2N}$ & ${4N}$	& ${8N}$	\\
%         \midrule %%% тонкий разделитель. Отделяет названия столбцов. Обязателен по ГОСТ 2.105 пункт 4.4.5 
%     	Прямоугольное 	& 8.72 	 & 8.77		& 8.77		\\
%     	Ханна		& 7.96 	 & 7.93		& 7.93		\\
%     	Хэмминга	& 8.72 	 & 8.77		& 8.77		\\
%     	Блэкмана	& 8.72 	 & 8.77		& 8.77		\\
%         \bottomrule %%% нижняя линейка
% 	\end{tabular}%
% \end{table}

% \section{Таблица с многострочными ячейками и примечанием}

% Таблицы \ref{tbl:test3} и \ref{tbl:test4} "--- пример реализации расположения примечания в соответствии с ГОСТ 2.105. Каждый вариант со своими достоинствами и недостатками. Вариант через \verb|tabulary| хорошо подбирает ширину столбцов, но сложно управлять вертикальным выравниванием, \verb|tabularx| "--- наоборот.
% \begin{table} [ht]%
% 	\caption{Нэ про натюм фюйзчыт квюальизквюэ}%
% 	\label{tbl:test3}% label всегда желательно идти после caption
%     \setlength\extrarowheight{6pt} %вот этим управляем расстоянием между рядами, \arraystretch даёт неудачный результат
%     \setlength{\tymin}{1.9cm}% минимальная ширина столбца
% 	\begin{tabulary}{\textwidth}{@{}>{\zz}L >{\zz}C >{\zz}C >{\zz}C >{\zz}C@{}}% Вертикальные полосы не используются принципиально, как и лишние горизонтальные (допускается по ГОСТ 2.105 пункт 4.4.5) % @{} позволяет прижиматься к краям
%         \toprule     %%% верхняя линейка
%     	доминг лаборамюз эи ыам (Общий съём цен шляп (юфть)) & Шеф взъярён &
%     	адвыржаряюм &
%     	тебиквюэ элььэефэнд мэдиокретатым &
%     	Чэнзэрет мныжаркхюм	\\
%         \midrule %%% тонкий разделитель. Отделяет названия столбцов. Обязателен по ГОСТ 2.105 пункт 4.4.5 
%          Эй, жлоб! Где туз? Прячь юных съёмщиц в~шкаф Плюш изъят. Бьём чуждый цен хвощ! &
%         ${\approx}$ &
%         ${\approx}$ &
%         ${\approx}$ &
%         $ + $ \\
%         Эх, чужак! Общий съём цен &
%         $ + $ &
%         $ + $ &
%         $ + $ &
%         $ - $ \\
%         Нэ про натюм фюйзчыт квюальизквюэ, аэквюы жкаывола мэль ку. Ад граэкйж плььатонэм адвыржаряюм квуй, вим емпыдит коммюны ат, ат шэа одео &
%         ${\approx}$ &
%         $ - $ &
%         $ - $ &
%         $ - $ \\
%         Любя, съешь щипцы, "--- вздохнёт мэр, "--- кайф жгуч. &
%         $ - $ &
%         $ + $ &
%         $ + $ &
%         ${\approx}$ \\
%         Нэ про натюм фюйзчыт квюальизквюэ, аэквюы жкаывола мэль ку. Ад граэкйж плььатонэм адвыржаряюм квуй, вим емпыдит коммюны ат, ат шэа одео квюаырэндум. Вёртюты ажжынтиор эффикеэнди эож нэ. &
%         $ + $ &
%         $ - $ &
%         ${\approx}$ &
%         $ - $ \\
%         \midrule%%% тонкий разделитель
%         \multicolumn{5}{@{}p{\textwidth}}{%
%             \vspace*{-4ex}% этим подтягиваем повыше
%             \hspace*{2.5em}% абзацный отступ - требование ГОСТ 2.105
%             Примечание "---  Плюш изъят: <<$+$>> "--- адвыржаряюм квуй, вим емпыдит; <<$-$>> "--- емпыдит коммюны ат; <<${\approx}$>> "--- Шеф взъярён тчк щипцы с~эхом гудбай Жюль. Эй, жлоб! Где туз? Прячь юных съёмщиц в~шкаф. Экс-граф?
%         }
%         \\
%         \bottomrule %%% нижняя линейка
% 	\end{tabulary}%
% \end{table}

% Из-за того, что таблица \ref{tbl:test3} не помещается на той же странице (при компилировании pdflatex), всё её содержимое переносится на следующую, ближайшую, а этот текст идёт перед ней.
% \begin{table} [ht]%
% 	\caption{Любя, съешь щипцы, "--- вздохнёт мэр, "--- кайф жгуч}%
% 	\label{tbl:test4}% label всегда желательно идти после caption
%     \renewcommand{\arraystretch}{1.6}%% Увеличение расстояния между рядами, для улучшения восприятия.
% 	\def\tabularxcolumn#1{m{#1}}
% 	\begin{tabularx}{\textwidth}{@{}>{\raggedright}X>{\centering}m{1.9cm} >{\centering}m{1.9cm} >{\centering}m{1.9cm} >{\centering\arraybackslash}m{1.9cm}@{}}% Вертикальные полосы не используются принципиально, как и лишние горизонтальные (допускается по ГОСТ 2.105 пункт 4.4.5) % @{} позволяет прижиматься к краям
%         \toprule     %%% верхняя линейка
%     	доминг лаборамюз эи ыам (Общий съём цен шляп (юфть)) & Шеф взъярён &
%     	адвыр\-жаряюм &
%     	тебиквюэ элььэефэнд мэдиокретатым &
%     	Чэнзэрет мныжаркхюм	\\
%         \midrule %%% тонкий разделитель. Отделяет названия столбцов. Обязателен по ГОСТ 2.105 пункт 4.4.5 
%          Эй, жлоб! Где туз? Прячь юных съёмщиц в~шкаф Плюш изъят. Бьём чуждый цен хвощ! &
%         ${\approx}$ &
%         ${\approx}$ &
%         ${\approx}$ &
%         $ + $ \\
%         Эх, чужак! Общий съём цен &
%         $ + $ &
%         $ + $ &
%         $ + $ &
%         $ - $ \\
%         Нэ про натюм фюйзчыт квюальизквюэ, аэквюы жкаывола мэль ку. Ад граэкйж плььатонэм адвыржаряюм квуй, вим емпыдит коммюны ат, ат шэа одео &
%         ${\approx}$ &
%         $ - $ &
%         $ - $ &
%         $ - $ \\
%         Любя, съешь щипцы, "--- вздохнёт мэр, "--- кайф жгуч. &
%         $ - $ &
%         $ + $ &
%         $ + $ &
%         ${\approx}$ \\
%         Нэ про натюм фюйзчыт квюальизквюэ, аэквюы жкаывола мэль ку. Ад граэкйж плььатонэм адвыржаряюм квуй, вим емпыдит коммюны ат, ат шэа одео квюаырэндум. Вёртюты ажжынтиор эффикеэнди эож нэ. &
%         $ + $ &
%         $ - $ &
%         ${\approx}$ &
%         $ - $ \\
%         \midrule%%% тонкий разделитель
%         \multicolumn{5}{@{}p{\textwidth}}{%
%             \vspace*{-4ex}% этим подтягиваем повыше
%             \hspace*{2.5em}% абзацный отступ - требование ГОСТ 2.105
%             Примечание "---  Плюш изъят: <<$+$>> "--- адвыржаряюм квуй, вим емпыдит; <<$-$>> "--- емпыдит коммюны ат; <<${\approx}$>> "--- Шеф взъярён тчк щипцы с~эхом гудбай Жюль. Эй, жлоб! Где туз? Прячь юных съёмщиц в~шкаф. Экс-граф?
%         }
%         \\
%         \bottomrule %%% нижняя линейка
% 	\end{tabularx}%
% \end{table}

% %\newpage
% %============================================================================================================================

% \section{Параграф - два} \label{sect3_2}

% Некоторый текст.

% %\newpage
% %============================================================================================================================

% \section{Параграф с подпараграфами} \label{sect3_3}

% \subsection{Подпараграф - один} \label{subsect3_3_1}

% Некоторый текст.

% \subsection{Подпараграф - два} \label{subsect3_3_2}

% Некоторый текст.

% \clearpage
```

## Dissertation/part5.tex

```latex
\chapter{Метод построения архитектуры компактной многозадачной нейронной сети на основе комбинации неструктурированного разреженного обучения и комбинаторно-оптимизационной настройки разделяемых параметров} \label{chapt5}

\section{Классические методы иерархического многозадачного обучения} \label{sec:classic_hmtl}

\begin{figure}[h]
	\centering
    \begin{subfigure}[t]{0.36\linewidth}
        \centering
        \includegraphics[width=0.36\linewidth]{images/mtl_graph_flat.png}
        \caption{«Плоская» архитектура}
    \end{subfigure}
    \begin{subfigure}[t]{0.63\linewidth}
        \centering
        \includegraphics[width=0.63\linewidth]{images/mtl_graph_tree.png}
        \caption{Иерархическая архитектура}
    \end{subfigure}
	\caption{Архитектура многозадачных нейронных сетей}
	\label{fig:mtl_graph}
\end{figure}

\textbf{Иерархическое многозадачное обучение (Hierarchical Multi-Task Learning, HMTL)} является расширением классической парадигмы многозадачного обучения, в котором структура разделения параметров между задачами организуется в виде дерева или графа (см. Рис.~\ref{fig:mtl_graph}). В отличие от «плоского» (flat) подхода, где все задачи используют общий кодировщик (shared encoder) и независимые декодеры, в иерархическом многозадачном обучении более тесно связанные задачи совместно используют параметры на более низких (близких к входу) уровнях сети, а затем ветвятся в специализированные под-сети на более высоких уровнях. Такая организация отражает семантические или структурные зависимости между задачами.

Ключевые отличия иерархического подхода от классического:
\begin{enumerate}
    \item \textbf{Архитектура:} Вместо единой точки разделения (один общий кодировщик) используется \textit{древовидная или графовая структура} с множественными точками ветвления.
    \item \textbf{Принцип разделения параметров:} Параметры разделяются \textit{селективно и асимметрично}. Задачи, обладающие более высокой синергией, делят большее количество слоёв.
    \item \textbf{Моделирование взаимосвязей:} Явно учитывается \textit{иерархия или граф связей} между задачами, что позволяет лучше моделировать реальные отношения (например, общие суперклассы в классификации, вложенные подзадачи).
    \item \textbf{Управление конфликтом:} Потенциально конфликтующие задачи могут быть изолированы в разных ветвях дерева на ранних этапах, что снижает негативную интерференцию.
\end{enumerate}

Цель иерархического многозадачного обучения --- максимизировать позитивный трансфер знаний между тесно связанными задачами, минимизировать интерференцию между слабо связанными и, в итоге, достичь лучшего баланса между общей производительностью и эффективностью использования параметров модели.

Методы построения иерархических многозадачных архитектур можно условно разделить на две категории: (1) методы, основанные на \textit{предварительном знании} о структуре задач, и (2) методы \textit{автоматического} построения иерархии на основе данных. Ниже представлен краткий обзор ключевых работ в этой области.

В методах, основанных на предварительном знании, иерархия задач задаётся экспертом на основе доменных знаний.

\textbf{Hierarchical Deep Multi-task learning for Classification of Patient Diagnoses}~\cite{malakouti2022hierarchical}. Метод применяется для медицинской диагностики, где заболевания организованы в иерархическую таксономию (например, МКБ-10). Архитектура нейронной сети зеркально отражает эту иерархию: общие слои в корне дерева извлекают признаки для широких категорий болезней, а специализированные ветви на листьях отвечают за диагнозы конкретных заболеваний. \textbf{Плюсы:} Высокая интерпретируемость, эффективное использование медицинской таксономии. \textbf{Минусы:} Требует существующей и чёткой иерархии задач, неприменим в случаях, когда зависимости между задачами неизвестны или сложны.

\textbf{A Hierarchical Multi-Task Learning Framework for Semantic Annotation in Tabular Data}~\cite{wu2024hierarchical}. Метод предназначен для семантической аннотации колонок в таблицах. Задачи организованы в два уровня: верхний уровень классифицирует общий тип данных колонки (например, «персональные данные»), а нижний уровень определяет конкретный семантический тип (например, «имя», «адрес»). \textbf{Плюсы:} Естественное моделирование задачи с иерархией «общее-частное». \textbf{Минусы:} Жёстко заданная двухуровневая структура, не поддаётся обобщению на произвольные графы зависимостей.

В методах автоматического построения иерархии стремятся выявить структуру синергии между задачами из данных или задать её через обобщённые архитектурные шаблоны.

\textbf{HiNet: Novel Multi-Scenario \& Multi-Task Learning with Hierarchical Information Extraction}~\cite{zhou2023hinet}. Метод предложен для промышленных рекомендательных систем, работающих в нескольких сценариях (например, поиск и лента новостей). HiNet использует иерархическую структуру «сценарий → задача»: общий блок извлекает универсальные пользовательские представления, затем специализированные блоки адаптируются под конкретный сценарий, и далее следуют блоки для отдельных задач внутри сценария. \textbf{Плюсы:} Позволяет эффективно разделять знания между сценариями и задачами. \textbf{Минусы:} Структура «сценарий-задача» по-прежнему задаётся вручную, автоматизируется только обучение внутри этой структуры.

\textbf{Hierarchical Adaptive Fine-Tuning Framework for Enhancing Multi-Task Learning in Large-Scale Models}~\cite{wang2025hierarchical}. Этот метод работает в парадигме дообучения (fine-tuning) больших предобученных моделей (например, BERT, ViT). Авторы предлагают иерархический процесс дообучения, где сначала обновляются параметры, наиболее общие для всех задач, затем --- параметры для групп родственных задач, и, наконец, --- специфичные для каждой задачи. \textbf{Плюсы:} Эффективное управление катастрофическим забыванием при дообучении, улучшенный трансфер. \textbf{Минусы:} Требует предобученной модели большого размера, сама структура групп задач может потребовать предварительного анализа.

\textbf{Refined analysis and a hierarchical multi-task learning approach for loan fraud detection}~\cite{chen2022refined}. В работе для обнаружения мошенничества с кредитами предлагается разложить сложную задачу на иерархию более простых подзадач (например, выявление поддельных документов, анализ поведения). Структура строится на основе анализа данных и экспертных знаний, после чего обучается соответствующая иерархическая сеть. \textbf{Плюсы:} Улучшает интерпретируемость модели в критической области (фрод-детекция). \textbf{Минусы:} Сильно зависит от качества экспертного анализа для построения иерархии.

\textbf{Специализированные архитектурные шаблоны и алгоритмы обучения}.

\textbf{Hierarchical Multi-Task Learning with CTC and Recursive Operation}~\cite{kusunoki24_interspeech}. Метод разработан для последовательностных задач, таких как распознавание речи или рукописного текста. Он комбинирует Connectionist Temporal Classification (CTC) с рекурсивной операцией для построения иерархии представлений на разных временных шкалах. Низкоуровневые задачи предсказывают фонемы, высокоуровневые --- слова или фразы. \textbf{Плюсы:} Эффективно использует иерархическую природу временных последовательностей. \textbf{Минусы:} Специализирован на последовательных данных, менее применим к другим типам задач.

\textbf{End-to-end aspect-based sentiment analysis with hierarchical multi-task learning}~\cite{wang2021end}. Для анализа тональности по аспектам (ABSA) предлагается единая модель, которая решает связанные подзадачи: выделение аспектов, определение их категорий и классификацию тональности. Эти задачи организованы в иерархию, где выходы одного уровня служат входом или контекстом для следующего. \textbf{Плюсы:} Позволяет решать комплексную задачу ABSA в едином конвейере, улучшая согласованность. \textbf{Минусы:} Иерархия жёстко задана спецификой задачи ABSA.

\textbf{A Multi-task Learning Balanced Attention Convolutional Neural Network Model for Few- shot Underwater Acoustic Target Recognition}~\cite{huang2025multi}. В условиях малого количества данных для распознавания подводных акустических целей предлагается иерархическая многозадачная архитектура с механизмом сбалансированного внимания. Модель обучается совместно на нескольких связанных задачах классификации целей, что способствует выработке более робастных и общих акустических признаков. \textbf{Плюсы:} Эффективен в условиях few-shot обучения. \textbf{Минусы:} Архитектура и набор задач заточены под конкретную предметную область.

\textbf{Fully-adaptive Feature Sharing in Multi-Task Networks with Applications in Person Attribute Classification}~\cite{lu2017fully}. Одна из ранних фундаментальных работ, предлагающая алгоритм автоматического обучения структуры разделения признаков. Модель начинает обучение как полностью разделённая сеть, а в процессе обучения связи (параметры) между слоями разных задач могут «срастаться» (устанавливаться), если это приводит к улучшению функции потерь. \textbf{Плюсы:} Полная адаптивность, не требует априорных предположений о структуре задач. \textbf{Минусы:} Высокая вычислительная сложность, поиск оптимальной структуры может быть неустойчивым.

\textbf{KNOWLEDGE DISTILLATION FROM LANGUAGE MODEL TO ACOUSTIC MODEL: A HIERARCHICAL MULTI-TASK LEARNING APPROACH}~\cite{lee2022knowledge}. В этой работе иерархическое многозадачное обучение используется как механизм дистилляции знаний от большой языковой модели (LM) к акустической модели (AM) для распознавания речи. Иерархия задач строится так, чтобы постепенно передавать лингвистические знания с высоких уровней LM на низкие уровни AM. \textbf{Плюсы:} Эффективный метод дистилляции для кросс-модальных задач. \textbf{Минусы:} Сложность реализации, требует наличия мощной учительской модели.

Анализ существующих методов показывает, что иерархическое многозадачное обучение является мощным инструментом для повышения эффективности и интерпретируемости моделей в случаях, когда между задачами существуют явные или латентные структурированные зависимости. Основными \textbf{проблемами} в области остаются:
\begin{itemize}
    \item Необходимость в априорном знании структуры задач или в ресурсоёмких методах её автоматического обнаружения.
    \item Сложность масштабирования на большое количество разнородных задач.
    \item Отсутствие универсальных алгоритмов построения иерархии, пригодных для произвольных наборов задач, особенно в условиях жёстких ограничений на размер модели, что актуально для встраиваемых систем.
\end{itemize}
Это обосновывает необходимость разработки новых методов, которые бы сочетали автоматическое выявление синергии с построением компактных иерархических архитектур, ориентированных на работу в условиях ограниченных ресурсов.



























\section{Классические методы сжатия нейронных сетей на основе гипотезы о лотерейных билетах} \label{sec:classic_compress_nn_base_on_lth}

\begin{figure}[h]
    \centering
    \includegraphics[width=0.95\linewidth]{images/lth_arch.png}
    \caption{Принцип работы гипотезы о лотерейных билетах. Множество зеленых вершин образует разреженную подсеть («выигрышный билет»)}
	\label{fig:lth_arch}
\end{figure}

\textbf{Гипотеза «лотерейного билета» (Lottery Ticket Hypothesis, LTH)}, впервые сформулированная Франклом и Карбоном в 2018 году \cite{frankle2018lottery}, представляет собой фундаментальное утверждение о природе обучения глубоких нейронных сетей. Согласно этой гипотезе, в случайно инициализированной плотной нейронной сети содержатся \textit{разреженные подсети («выигрышные билеты»)} которые, будучи изолированно обученными с их исходной инициализацией, способны достичь точности, сопоставимой с исходной плотной сетью, за аналогичное или меньшее число итераций обучения (см. Рис.~\ref{fig:lth_arch}).

Теоретическая значимость гипотезы «лотерейного билета» заключается в пересмотре традиционных представлений о необходимости перепараметризации для успешного обучения глубоких сетей. Гипотеза предполагает, что успех обучения определяется не столько общим количеством параметров, сколько наличием определённой \textit{подсети}, эффективно использующей начальную случайную инициализацию.

Практическая ценность гипотезы «лотерейного билета» проявляется в разработке эффективных алгоритмов \textbf{разреженного обучения} — процедуры целенаправленного удаления наименее значимых параметров сети с целью сокращения её вычислительной сложности и размера при сохранении производительности. Стандартный пайплайн, основанный на гипотезе «лотерейного билета», включает: (1) обучение исходной плотной сети, (2) прунинг по определённому критерию, (3) сброс оставшихся параметров к исходной инициализации, (4) повторное обучение полученной разреженной подсети.

Алгоритмы разреженного обучения классифицируются по нескольким ключевым признакам: уровень гранулярности, критерий важности и время применения.

\textbf{1. По уровню гранулярности:}
\begin{itemize}
    \item \textbf{Неструктурированное разреженное обучение}: Удаление отдельных весов (параметров) независимо от их положения в тензоре. Позволяет достичь высокой степени разреженности (до 90-95\%), но не обеспечивает прямого ускорения инференса на стандартных CPU/GPU, оптимизированных для плотных матричных операций. Требует специализированных форматов хранения (CSR, CSC) и библиотек.
    
    \item \textbf{Структурированное разреженное обучение (Structured Pruning)}: Удаление целых структурных единиц: каналов свёрток, фильтров, нейронов полносвязных слоёв. Обеспечивает прямое ускорение на обычном оборудовании, но обычно приводит к большему падению точности при той же степени сжатия из-за удаления целых блоков признаков.
    
    \item \textbf{Полуструктурированное разреженное обучение}: Компромиссные методы, например, разреженное обучение блоков весов определённой формы (e.g., $2 \times 2$), балансирующие между степенью сжатия и аппаратной эффективностью.
\end{itemize}

\textbf{2. По критерию важности параметров:}
\begin{itemize}
    \item \textbf{Разреженное обучение по величине (Magnitude-based)}: Удаление весов с наименьшими абсолютными значениями. Наиболее распространённый эвристический метод, основанный на предположении, что малые веса вносят незначительный вклад в выход сети.
    
    \item \textbf{Разреженное обучение на основе градиентов (Gradient-based)}: Оценка важности параметров через их влияние на функцию потерь с использованием информации о градиентах.
    
    \item \textbf{Разреженное обучение на основе вклада в активацию}: Оценка важности через анализ активаций нейронов или каналов.
\end{itemize}

\textbf{3. По времени применения:}
\begin{itemize}
    \item \textbf{Разреженное обучение после обучения}: Применяется к уже обученной модели. Наиболее прост в реализации, но может требовать дорогостоящего переобучения.
    
    \item \textbf{Разреженное обучение во время обучения}: Разреженное обучение интегрирован в процесс обучения, что позволяет сети адаптироваться к удаляемым связям. Более эффективен, но сложнее в реализации.
\end{itemize}

Гипотеза «лотерейного билета» успешно адаптируется для задач многозадачного обучения (MTL). Стандартный подход предполагает использование архитектуры с \textbf{общим кодировщиком и несколькими специализированными декодерами (task-specific heads)}. В этом контексте гипотеза «лотерейного билета» применяется следующим образом:

\begin{enumerate}
    \item Создаётся плотная многозадачная модель с общим кодировщиком, разделяемым между всеми задачами, и независимыми декодерами для каждой задачи.
    \item Модель обучается на всех задачах совместно до сходимости.
    \item К полученной модели применяется алгоритм разреженное обучения, который идентифицирует «выигрышный билет» — разреженную подсеть, сохраняющую высокую производительность по всем задачам.
    \item Параметры найденной подсети сбрасываются к значениям на ранних этапах обучения (или к исходной инициализации), после чего проводится дообучение.
\end{enumerate}

\textbf{LT4REC: A Lottery Ticket Hypothesis Based Multi-task Practice for Video Recommendation System} \cite{xiao2020lt4rec} представляет собой адаптацию гипотезы «лотерейного билета» для рекомендательных систем. Авторы предлагают метод совместного обучения множества задач рекомендаций с использованием специализированных бинарных масок для каждого слоя сети. Эти маски определяют, какие нейроны активны для каждой конкретной задачи, формируя таким образом «выигрышные билеты» для различных сценариев рекомендаций. Основное преимущество подхода — значительное сокращение общего количества активных параметров при сохранении качества рекомендаций. Однако метод требует тщательной настройки процесса обучения масок и может быть вычислительно затратным.

Другие примеры применения гипотезы «лотерейных билетов» в многозадачном обучении включают:
\begin{itemize}
    \item \textbf{Медицинская диагностика}: Поиск разреженных подсетей для совместной классификации различных заболеваний, где общие слои извлекают универсальные биомаркеры, а специализированные ветви фокусируются на специфических патологиях.
    
    \item \textbf{Автономное вождение}: Применение структурированного разреженного обучения к многозадачным сетям, одновременно решающим задачи детектирования объектов, сегментации дороги и оценки глубины.
    
    \item \textbf{Обработка естественного языка}: Обнаружение «выигрышных билетов» в трансформерах, решающих несколько связанных задач (например, NER, классификация интентов, анализ тональности) с общим BERT-энкодером.
\end{itemize}

\textbf{Преимущества применения гипотезы «лотерейных билетов» в многозадачном обучении:}
\begin{itemize}
    \item \textbf{Параметрическая эффективность}: Позволяет создавать компактные многозадачные модели с минимальной деградацией производительности.
    \item \textbf{Автоматическое определение структуры}: «Выигрышный билет» может неявно отражать синергию между задачами через паттерн активации нейронов.
    \item \textbf{Универсальность}: Метод применим к широкому спектру архитектур и наборов задач.
\end{itemize}

\textbf{Ограничения и вызовы:}
\begin{itemize}
    \item \textbf{Вычислительная сложность}: Процесс поиска «выигрышных билетов» часто требует многократного обучения и разреженного обучения моделей.
    \item \textbf{Неструктурированная разреженность}: Большинство методов на основе гипотезы «лотерейных билетов» порождают неструктурированную разреженность, не дающую прямого выигрыша в скорости инференса.
    \item \textbf{Сложность балансировки задач}: В многозадачном контексте прунинг может непредсказуемо влиять на разные задачи, требуя специальных стратегий для сохранения баланса.
    \item \textbf{Эмпиричность}: Критерии выбора «выигрышного билета» часто определяются эмпирически.
\end{itemize}

Таким образом, гипотеза «лотерейного билета» предоставляет мощный концептуальный и практический инструмент для создания эффективных многозадачных моделей. Однако её успешное применение требует решения ряда методологических и вычислительных задач, особенно в условиях ресурсных ограничений, характерных для встраиваемых систем.










\section{Метод построения архитектуры компактной многозадачной нейронной сети на основе комбинации неструктурированного разреженного обучения и комбинаторно-оптимизационной настройки разделяемых параметров} \label{sec:comb_hmtl_lth}

Многозадачное обучение (Multi-task Learning, MTL) предлагает альтернативу раздельным моделям посредством использования общих кодировщиков и специализированных декодеров, что позволяет сократить количество параметров и задержку инференса \cite{liu2019end, ruder2019latent}. В крупномасштабных архитектурах многозадачное обучение демонстрирует высокую эффективность, позволяя достичь синергетического эффекта за счёт совместного использования признаков между задачами \cite{chu2023qwen}. Однако при переносе многозадачного обучения на компактные модели, предназначенные для работы в условиях ограниченных ресурсов, возникает ряд фундаментальных проблем. В частности, при ограниченной ёмкости сети слабокоррелированные или конфликтующие задачи могут приводить к деструктивной интерференции градиентов, что существенно снижает точность предсказаний по сравнению с изолированным обучением. Кроме того, проектирование эффективной архитектуры разделения параметров в условиях жёстких бюджетных ограничений представляет собой нетривиальную задачу, требующую учёта специфики конкретного набора задач и их взаимосвязей.

Для преодоления указанных проблем в работе рассматриваются два перспективных направления: иерархическое многозадачное обучение (Hierarchical Multi-Task Learning, HMTL) и гипотеза «лотерейного билета» (Lottery Ticket Hypothesis, LTH). Каждый из этих подходов имеет свои преимущества, однако в отдельности они обладают существенными недостатками, ограничивающими их практическую применимость для создания компактных многозадачных систем.

\textbf{Ограничения иерархического многозадачного обучения.} Иерархическое многозадачное обучение предлагает строить архитектуру в виде дерева или графа, где тесно связанные задачи совместно используют параметры на более низких уровнях сети, а затем ветвятся в специализированные под-сети. Теоретически, такой подход позволяет оптимально распределять параметры между задачами, максимизируя позитивный трансфер и минимизируя интерференцию. Однако на практике иерархическое многозадачное обучение сталкивается с двумя критическими ограничениями. Во-первых, для построения иерархии требуется априорное знание о структуре взаимосвязей между задачами, которое часто отсутствует или является неполным. Во-вторых, и что более важно, поиск эффективной архитектуры в пространстве возможных иерархий представляет собой комбинаторную задачу: число возможных структур растёт экспоненциально с увеличением числа задач и глубины сети, что делает полный перебор вычислительно неосуществимым даже для компактных архитектур. Как следствие, применение иерархического многозадачного обучения на практике ограничивается либо простыми эвристиками, либо задачами, где иерархия известна заранее из предметной области.

\textbf{Ограничения гипотезы «лотерейного билета» в контексте многозадачного обучения.} Гипотеза «лотерейного билета» предлагает альтернативный подход к оптимизации архитектуры: вместо ручного проектирования иерархии, гипотеза «лотерейного билета» позволяет автоматически находить разреженные подсети внутри плотных моделей, сохраняющие производительность исходной сети. В многозадачном контексте этот подход потенциально способен автоматически выявлять внутреннюю структуру разделения параметров, отражающую синергию между задачами. Однако при наивном применении гипотезы «лотерейного билета» к многозадачному обучению возникает серьёзная проблема. Стандартный пайплайн предполагает использование архитектуры с максимально общим кодировщиком (например, где все слои общие для всех задач) и минимальными специализированными декодерами. В этом случае алгоритм разреженного обучения, удаляя наименее значимые веса, будет сохранять большое количество общих нейронов даже на глубоких слоях, поскольку они имеют высокие абсолютные значения весов из-за совместного обучения на всех задачах. Это приводит к тому, что результирующая разреженная подсеть содержит глубокие общие слои, которые являются основной причиной градиентной интерференции и деградации точности. Таким образом, хотя гипотеза «лотерейного билета» и способна автоматически находить некоторую иерархическую структуру, она часто приводит к архитектурам с избыточным количеством глубоких общих параметров, что противоречит эмпирическим выводам о необходимости ограничения глубины общего кодировщика.

\textbf{Комбинация двух подходов: теоретическое обоснование.} Таким образом, оба метода в отдельности имеют теоретические и практические ограничения. Иерархическое многозадачное обучение может найти оптимальную архитектуру, но требует экспоненциального перебора. Гипотеза «лотерейного билета» позволяет автоматически и быстро находить детальную иерархию, но при отсутствии правильных архитектурных ограничений приводит к субоптимальным решениям с глубокими общими слоями. Однако, оба подхода могут быть объединены для взаимной компенсации недостатков. Ключевая идея заключается в том, чтобы использовать иерархическое многозадачное обучение для грубой настройки глобальной структуры сети (определения глубины общего кодировщика), а гипотеза «лотерейного билета» — для детальной оптимизации паттерна разделения параметров внутри заданной глобальной структуры. Такая двухуровневая стратегия позволяет сократить пространство поиска с экспоненциального до линейного и одновременно избежать проблемы глубоких общих слоёв.

\begin{figure}[h]
	\centering
    \begin{subfigure}[t]{0.49\linewidth}
        \centering
        \includegraphics[width=0.49\linewidth]{images/mtl_lth_algo_stage_1.png}
        \caption{Первый этап (глобальная настройка)}
    \end{subfigure}
    \begin{subfigure}[t]{0.49\linewidth}
        \centering
        \includegraphics[width=0.49\linewidth]{images/mtl_lth_algo_2.png}
        \caption{Второй этап (детальная оптимизация)}
    \end{subfigure}
	\caption{Метод автоматизированного построения эффективной иерархической многозадачной архитектуры}
	\label{fig:mtl_lth_algo}
\end{figure}

\textbf{Предлагаемый двухэтапный метод.} На основании приведённых выше соображений в работе предлагается метод, обобщающий принципы иерархического многозадачного обучения и гипотезы «лотерейного билета» для автоматизированного построения эффективной иерархической многозадачной архитектуры. Основная идея заключается в разделении процесса архитектурного поиска на две стадии: глобальную и детальную (см. Рис.~\ref{fig:mtl_lth_algo}).

\textit{Первый этап (глобальная настройка).} На этом этапе определяется количество общих слоёв $x$, задающее глобальную структуру сети. Для базовой однозадачной сети из $L$ слоёв рассматриваются конфигурации $c_x$, в которых первые $x$ слоёв являются общими для всех задач (кодировщик), а оставшиеся $L - x$ слоёв образуют задачи-специфичные декодеры. Важно отметить, что выбор слишком малого $x$ (недостаточное разделение) приводит к тому, что декодеры становятся чрезмерно большими, что увеличивает общий размер модели и снижает параметрическую эффективность. С другой стороны, выбор слишком большого $x$ (избыточное разделение) ведёт к глубокой общей части и, как следствие, к интерференции задач. Таким образом, задача первого этапа сводится к выбору такого $x$, который обеспечивает баланс между синергией задач (достигаемой за счёт общих слоёв) и их интерференцией, а также ограничивает рост декодеров. Важно подчеркнуть, что число рассматриваемых конфигураций $c_x$ линейно ($L$ вариантов), что делает этот этап вычислительно доступным в отличие от экспоненциального перебора полных иерархий.

\textit{Второй этап (детальная оптимизация).} После выбора глобальной структуры $c_x$ к предварительно обученной многозадачной модели применяется неструктурированное величинное разреженное обучение на основе гипотезы «лотерейного билета». На этом этапе решаются две подзадачи. Во-первых, разреженное обучение позволяет выявить детальную иерархическую структуру разделения параметров внутри заданной глобальной архитектуры: какие именно нейроны и связи являются критически важными для каждой задачи, а какие могут быть удалены. Во-вторых, поскольку глобальная структура уже ограничивает глубину общих слоёв (исключая слишком глубокие общие слои, вызывающие интерференцию), разреженное обучение может безопасно выбирать веса из общего кодировщика. Таким образом, гипотеза «лотерейного билета» на втором этапе не только находит детальную иерархию, но и выполняет эффективное сжатие модели, сохраняя высокую производительность.

\textbf{Формальное описание метода.} Пусть $\mathcal{A}(x)$ — множество архитектур с фиксированной глубиной общего кодировщика $x$ и произвольными паттернами разделения весов внутри декодеров. Тогда задача поиска эффективной архитектуры может быть сформулирована как:

\begin{equation}
    (x^*, m^*) = \arg\min_{x \in \{1,\dots,L\}} \arg\min_{m \in \mathcal{M}(x)} \mathcal{L}_{\text{MTL}}(\theta \odot m),
\end{equation}

где $\mathcal{M}(x)$ — множество допустимых масок разреженного обучения для архитектур из $\mathcal{A}(x)$, $\theta$ — параметры обученной плотной модели, $\odot$ — поэлементное произведение (применение маски). Практически это означает, что мы сначала выбираем $x$, минимизирующий функцию потерь на валидационном множестве при полной модели, а затем внутри выбранной архитектуры ищем оптимальную маску $m$ через итеративное разреженное обучение и дообучение.

\textbf{Теоретическое обоснование эффективности двухэтапного подхода.} Предлагаемый метод имеет следующее теоретическое обоснование. Во-первых, сокращение пространства поиска с экспоненциального (все возможные иерархии) до линейного (число слоёв) достигается за счёт разделения задачи на два уровня: глобальный выбор структуры и детальная оптимизация весов. Это соответствует принципу иерархической оптимизации, где глобальные переменные определяются на верхнем уровне, а локальные — на нижнем. Во-вторых, введение жёсткого ограничения на глубину общих слоёв на первом этапе предотвращает возникновение глубоких общих нейронов на втором этапе (предотвращая интерференцию). В-третьих, применение гипотезы «лотерейного билета» на втором этапе позволяет автоматически адаптировать детальную структуру разделения под конкретный набор задач, выявляя тонкие взаимосвязи, которые могут быть неочевидны на уровне глобальной архитектуры.


\textbf{Алгоритм построения архитектуры}. Предлагаемый двухэтапный метод формализован в виде алгоритма~\ref{alg:mtl_lth}. На первом этапе выполняется перебор глубины общего кодировщика $x \in \{1,\dots,L\}$: для каждой конфигурации $c_x$ (первые $x$ слоёв общие, остальные $L-x$ --- задачи-специфичные декодеры) модель обучается до сходимости, и выбирается $x^*$ с наименьшей валидационной ошибкой. На втором этапе к выбранной архитектуре $c_{x^*}$ применяется итеративный неструктурированный величинное разреженное обучение: обучение до сходимости, удаление $\gamma$-процента весов с наименьшей величиной, сброс оставшихся весов к начальным значениям и дообучение. Процесс повторяется $N$ итераций до достижения целевого бюджета параметров $P$.

\begin{algorithm}[h]
    \caption{Двухэтапное построение компактной многозадачной архитектуры}
    \label{alg:mtl_lth}
    \begin{algorithmic}[1]
        \Require{$L$ слоёв; задачи $\mathcal{T}$; выборки $\mathcal{D}, \mathcal{D}_{\text{val}}$; бюджет $P$; итерации $N$; коэф. прунинга $\gamma$}
        \Ensure{Оптимальная разреженная архитектура $\theta^*$}
        
        \Comment{Этап 1: Глобальная настройка}
        \For{$x \gets 1$ \textbf{to} $L$}
            \State{Создать $c_x$: $x$ общих слоёв, $L-x$ --- декодеры}
            \State{Обучить $c_x$ на $\mathcal{D}$, вычислить $\mathcal{L}_{\text{val}}$}
            \State{$x^* \gets \arg\min_{x} \mathcal{L}_{\text{val}}$}
        \EndFor
        
        \Comment{Этап 2: Детальная оптимизация}
        \State{Создать $c_{x^*}$, обучить до сходимости, получить $\theta$, $m \gets \mathbf{1}_{|\theta|}$}
        \For{$iter \gets 1$ \textbf{to} $N$}
            \State{Удалить $\gamma$\% весов с наименьшей величиной: $m_j \gets 0$ при $|w_j| < \tau$}
            \State{Сбросить веса к $\theta_{\text{init}}$, дообучить $\theta \odot m$ на $\mathcal{D}$}
        \EndFor
        \State{\Return{$\theta^* \gets \theta \odot m$}}
    \end{algorithmic}
\end{algorithm}

\textbf{Ключевые особенности.} Разделение глобального и локального поиска сокращает пространство поиска с экспоненциального до линейного. Жёсткое ограничение глубины общих слоёв предотвращает интерференцию на втором этапе. Итеративное разреженное обучение автоматически выявляет детальную иерархию и обеспечивает параметрическую эффективность. Сложность алгоритма составляет $\mathcal{O}(L \cdot C_{\text{train}} + N \cdot C_{\text{prune}})$, где $L$ и $N$ --- малые константы.

\textbf{Сравниваемые стратегии.} Для валидации предложенного подхода в работе сравниваются четыре стратегии идентификации разреженных подсетей:

\begin{enumerate}
    \item \textbf{LT4REC}: Базовый адаптированный метод из рекомендательных систем \cite{xiao2020lt4rec}, применяющий специфичные для задач маски в процессе обучения многозадачной модели.
    \item \textbf{MTL-LTH}: Предлагаемый двухэтапный метод, описанный выше. На первом этапе выбирается оптимальная глубина общего кодировщика $x$, на втором — применяется неструктурированный величинное разреженное обучение с последующим дообучением.
    \item \textbf{Разделение с общим префиксом (Prefix Sharing, PS)}: Эвристический метод, который принудительно устанавливает полное разделение весов в первых $x$ слоях. Более глубокие слои распределяются по конкретным задачам на основе максимального абсолютного значения веса в соответствующих однозадачных моделях, формируя задаче-специфичный суффикс.
    \item \textbf{От большого к малому (Large-to-Small, LtS)}: Подход, вдохновлённый гипотезой «лотерейного билета», при котором сначала обучается большая, перепараметризованная многозадачная модель (с почти полностью общим кодировщиком), которая затем прунируется до размера однозадачной модели.
\end{enumerate}

Данная методология позволяет не только сравнить эффективность различных стратегий разреженного обучения в условиях многозадачного обучения, но и проанализировать, способен ли предложенный двухэтапный подход автоматически выявлять такие паттерны разделения параметров, которые согласуются с эффективной глубиной совместного использования слоёв, установленной эмпирически в предыдущих экспериментах. Это, в свою очередь, служит основой для формулировки нового метода автоматического построения архитектуры, сочетающего преимущества иерархического многозадачного обучения (глобальный контроль структуры) и гипотезы «лотерейного билета» (детальная автоматическая оптимизация).













\section{Экспериментальная оценка метода построения архитектуры компактной многозадачной нейронной сети на основе комбинации неструктурированного разреженного обучения и комбинаторно-оптимизационной настройки разделяемых параметров} \label{sec:exp_hmtl_lth}

\textbf{Датасеты}. Для задач классификации возраста (AC) и пола (GC) используется датасет Mozilla Common Voice~\cite{ardila2020common}. Образцы с отсутствующими метаданными исключаются из рассмотрения. В итоговом отобранном наборе содержится приблизительно 500K образцов мужской речи и 200K образцов женской речи. Для классификации возраста образцы группируются в три категории (до 30 лет, 30–60 лет, старше 60 лет) в соответствии с методикой работы~\cite{sanchez2022age}. Для задачи распознавания речевых команд (SCR) используется датасет Google Speech Commands V2~\cite{warden2018speech}, содержащий 35 классов команд. Все аудиозаписи ресемплируются с частотой 16~кГц и преобразуются в 64-канальные лог-мел-спектрограммы с использованием окна длительностью 20~мс и шагом 10~мс.





% \textbf{Метрики оценки}. Производительность моделей оценивается с помощью точности классификации (accuracy). Для комплексной оценки многозадачных моделей вводится метрика \emph{Снижение Точности (Accuracy Reduction, AR)}, определяемая как наихудшее относительное снижение точности по всем задачам по сравнению с их однозадачными базовыми уровнями. Из определения следует, что чем выше показатель AR, тем выше точность модели на всех решаемых ею задачах. Сложность модели оценивается через общее число обучаемых параметров, при этом для разреженных моделей указывается количество активных (непрунированных) параметров. Вычислительная сложность измеряется через количество операций (OPS), которое рассчитывается как суммарное число активных параметров для всех методов, за исключением LT4REC, где OPS равна сумме размеров всех специфичных для задач масок из-за невозможности повторного использования промежуточных активаций. Целью оптимизации является минимизация OPS при максимизации AR.

\textbf{Метрики оценки}. Производительность моделей оценивается с помощью точности классификации (accuracy). Для комплексной оценки многозадачных моделей вводится метрика \emph{Снижение Точности (Accuracy Reduction, AR)}, определяемая как наихудшее относительное снижение точности по всем задачам по сравнению с их однозадачными базовыми уровнями. Из определения следует, что чем выше показатель AR (т.е. чем меньше его абсолютное значение), тем выше точность модели на всех решаемых ею задачах.

Сложность модели оценивается по двум аспектам: параметрическая компактность и вычислительная сложность. Параметрическая компактность определяется через общее число обучаемых параметров, при этом для разреженных моделей указывается количество активных (непрунированных) параметров, что отражает объём памяти, необходимый для хранения модели.

Вычислительная сложность оценивается через количество арифметических операций (OPS — number of operations), которое рассчитывается как суммарное число операций умножения-сложения (MACs), требуемых для одного прохода модели. Для всех методов, за исключением LT4REC, OPS равна суммарному числу активных параметров. Для метода LT4REC, где каждая задача использует собственную маску, OPS рассчитывается как сумма размеров всех специфичных для задач масок, поскольку уникальные маски исключают повторное использование промежуточных активаций, что требует отдельных проходов инференса для каждой задачи.

Важно подчеркнуть, что в рамках данной работы показатель OPS используется как \textit{аппаратно-независимая оценка вычислительной сложности}, позволяющая сравнивать модели без привязки к конкретной аппаратной платформе. При этом в работе не делается утверждения, что сокращение теоретического числа операций автоматически приводит к пропорциональному ускорению инференса на реальном устройстве. Фактическое ускорение зависит от множества факторов, включая реализацию кода, архитектуру целевого процессора, поддержку разреженных операций на аппаратном уровне, а также формат хранения и способ представления разреженных весов модели (например, стандартные плотные тензоры против разреженных форматов, таких как CSR или CSC). Кроме того, неструктурированное разреженное обучение, используемый в методах MTL-LTH и LT4REC, создаёт разреженность на уровне отдельных весов, которая не обеспечивает прямого ускорения вычислений на стандартных процессорах, оптимизированных для плотных матричных операций, без использования специализированных библиотек или аппаратной поддержки. Таким образом, предлагаемые оценки OPS следует рассматривать как теоретическую меру вычислительной сложности, а не как прямое предсказание реальной производительности на целевых устройствах. Целью оптимизации в рамках исследования является минимизация теоретической вычислительной сложности (OPS) при максимизации точности (AR), что создаёт предпосылки для последующей оптимизации и ускорения на конкретных аппаратных платформах.





\textbf{Экспериментальные конфигурации}. Кодировщик сети состоит из восьми последовательных слоёв с 21 каналом в каждом слое. Каждый слой включает двумерную свёртку, пакетную нормализацию, функцию активации ReLU и остаточные соединения. Перед задачи-специфичной проекцией применяется механизм временного внимания. Архитектура содержит приблизительно 30K параметров, что соответствует высокопроизводительным базовым моделям для биометрических задач~\cite{sanchez2022age} и обеспечивает конкурентоспособную производительность на задаче распознавания команд. Валидация однозадачных моделей показала точность 96.2\% (GC), 67.2\% (AC) и 94.5\% (SCR), что близко соответствует установленным базовым уровням: 96.4\%~\cite{sanchez2022age}, 69.6\%~\cite{sanchez2022age} и 95.6\%~\cite{ayache2021speech} соответственно.

Для всесторонней оценки эффективности многозадачного обучения исследуется ряд архитектурных конфигураций. Эксперименты включают: (1) конфигурации с «жёстким» разделением параметров $c_1$--$c_8$, где $c_i$ обозначает $i$ общих слоёв в кодировщике; (2) применение метода MTL-LTH к архитектурам $c_1$--$c_8$; (3) реализацию LT4REC как с архитектурой $c_8$ при коэффициентах разреженного обучения  $\{10\%,15\%,25\%,40\%\}$, так и с архитектурами $c_4$/$c_5$ при коэффициенте разреженного обучения $60\%$; (4) подход Prefix Sharing (PS) на базе архитектуры $c_8$ с 5--7 общими префиксными слоями; (5) методологию Large-to-Small (LtS), использующую архитектуру $c_8$, масштабированную до начальных размеров ${720\text{к}, 1\text{М}}$ параметров с последующим агрессивным разреженным обучением до целевого бюджета в $30\text{к}$ параметров.

Все модели обучаются с использованием оптимизатора AdamW (штраф на веса 0.01, размер батча 64) с 5\% линейного прогрева и последующим косинусным затуханием до $10^{-3}$. Многозадачные модели используют сумму функций потерь кросс-энтропии. Результаты демонстрируют низкую дисперсию ($\sigma < 1\%$) по различным запускам. Обучение требует приблизительно 10 часов на один запуск на GPU NVIDIA Tesla H100 (80 ГБ).

\begin{table}[t]
    \caption{Снижение точности (AR) в многозадачном обучении в зависимости от глубины общего кодировщика и алгоритмов разреженного обучения. Все модели с «жёстким» разделением и сокращёнными декодерами (HS+RD) и MTL-LTH содержат около 30K параметров}
    \label{tab:c_x}
    \centering
    \begin{tabular}{|l|cc|c|c|}
    \hline
    $c_x$ & \multicolumn{2}{|c|}{\textbf{HS}${}^1$} & \textbf{HS+RD}${}^2$ & \textbf{MTL-LTH} \\
    \hline
    & \textbf{AR} & \textbf{РАЗМЕР, K} & & \\
    \hline
    $c_1$ & -4.7\% & 87.0 & & -4.1\% \\
    $c_2$ & -3.4\% & 79.1 & & -2.9\% \\
    $c_3$ & -1.4\% & 71.0 & & -2.8\% \\
    $c_4$ & \textbf{-1.3\%} & 63.0 & & -1.3\% \\
    $c_5$ & -2.1\% & 54.9 & -3.9\% & -1.3\% \\
    $c_6$ & -3.0\% & 46.9 & -4.7\% & -2.6\% \\
    $c_7$ & -3.0\% & 38.8 & -5.4\% & -3.0\% \\
    $c_8$ & -7.0\% & 30.7 & -9.6\% & -8.5\% \\
    \hline
    \multicolumn{5}{l}{\footnotesize{${}^1$ \textbf{HS} -- «жёсткое» разделение параметров}} \\
    \multicolumn{5}{l}{\footnotesize{${}^2$ \textbf{RD} -- сокращённые декодеры}} \\
    \end{tabular}
\end{table}

\textbf{Влияние глубины общего кодировщика на производительность}. Вначале анализируется зависимость производительности многозадачного обучения от глубины общего кодировщика. Как показано в Таблице~\ref{tab:c_x}, оптимальная конфигурация $c_4$ (четыре общих слоя) достигает AR = $-1.3\%$ (столбец \textbf{HS}). Производительность монотонно ухудшается при отклонении от этого оптимума: AR снижается как для конфигураций с большим ($c_5$--$c_8$), так и с меньшим ($c_1$--$c_3$) числом общих слоёв.

Примечательно, что конфигурация $c_2$ (два общих слоя, 79.1K параметров) показывает результаты хуже, чем $c_4$, демонстрируя, что ни увеличение ёмкости модели, ни уменьшение разделения параметров не компенсируют неоптимальность архитектурного дизайна. Это позволяет предположить, что конфигурации с недостаточным разделением слоёв формируют закодированные представления, не обладающие достаточной информативностью для всех задач.

Полученные результаты указывают на два критических требования: (1) общий кодировщик должен формировать богатые, «чистые» межзадачные представления, и (2) задачи-специфичные декодеры должны обладать достаточной сложностью для преобразования общих признаков. Недостаточное разделение ($c_1$--$c_3$) приводит к неадекватным общим представлениям, в то время как избыточное разделение ($c_5$--$c_8$) порождает чрезмерно обобщённые представления, с которыми не могут справиться декодеры ограниченной ёмкости.

\begin{table}[t]
    \caption{Экспериментальные результаты для оцениваемых алгоритмов разреженного обучения (LT4REC, MTL-LTH, PS и LtS)}
    \label{tab:pruning}
    \centering
    \begin{tabular}{|l|c|c|c|c|}
    \hline
    \textbf{Алгоритм} & \textbf{AR} & \textbf{РАЗМЕР, K} & \textbf{ОБЩИЕ, K}${}^1$ & \textbf{OPS, K} \\
    \hline
    \textbf{MTL-LTH} $c_4$ & -1.3\% & 30.0 & 6.7 & 30.0k \\
    \textbf{MTL-LTH} $c_5$ & -1.3\% & 30.5 & 12.1 & 30.5 \\
    \hline
    \textbf{LT4REC} $c_8$ 10\% & -9.4\% & 30.0 & 22.0 & 79.0 \\
    \textbf{LT4REC} $c_8$ 15\% & -9.0\% & 29.5 & 19.0 & 74.7 \\
    \textbf{LT4REC} $c_8$ 25\% & -9.1\% & 28.5 & 14.3 & 66.0 \\
    \textbf{LT4REC} $c_8$ 40\% & -9.4\% & 26.3 & 8.7 & 53.0 \\
    \textbf{LT4REC} $c_4$ 60\% & -9.3\% & 28.7 & 1.6 & 37.0 \\
    \textbf{LT4REC} $c_5$ 60\% & -9.8\% & 26.5 & 2.1 & 36.4 \\
    \hline
    \textbf{PS} 5 общ.сл${}^2$ & -20.5\% & 30.7 & 16.5 & 30.7 \\
    \textbf{PS} 6 общ.сл & -37.0\% & 30.7 & 20.5 & 30.7 \\
    \textbf{PS} 7 общ.сл & -43.1\% & 30.7 & 24.5 & 30.7 \\
    \hline
    \textbf{LtS} 720K & -6.5\% & 30.5 & 22.1 & 30.5k \\
    \textbf{LtS} 1M & -6.5\% & 32.2 & 23.5 & 32.5 \\
    \hline
    \multicolumn{5}{l}{\footnotesize{${}^1$\textbf{ОБЩИЕ}} -- количество разделяемых весов} \\
    \multicolumn{5}{l}{\footnotesize{${}^2$\textbf{общ.сл}} -- количество общих слоёв} \\
    \end{tabular}
\end{table}

\textbf{Сравнительный анализ алгоритмов поиска «выигрышных билетов»}. Экспериментальные результаты для всех оцениваемых алгоритмов прунинга (LT4REC, MTL-LTH, PS и LtS) представлены в Таблице~\ref{tab:pruning}. Наиболее эффективным подходом является MTL-LTH, применённый к архитектурам $c_4$/$c_5$, который достигает минимальной деградации точности (AR = $-1.3\%$) при сохранении компактности модели (30.0K параметров). Примечательно, что процесс автоматического обнаружения подсети демонстрирует поведение, аналогичное «жёсткому» разделению параметров — производительность монотонно улучшается по мере приближения архитектуры к оптимальным конфигурациям $c_4$/$c_5$. Это наблюдение показывает, что даже сложное разреженное обучение не может компенсировать принципиально неоптимальную структуру разделения (см. Таблицу~\ref{tab:c_x}).

Метод LT4REC демонстрирует значительную деградацию точности (AR $\approx$ $-9\%$) при схожем количестве параметров (26.3–30.0K), требуя множественных проходов инференса, что нивелирует вычислительную эффективность. Эвристический подход PS даёт неудовлетворительные результаты (лучший AR = $-20.5\%$), указывая на то, что простые эвристики распределения весов не способны уловить сложные межзадачные взаимосвязи.

Подход LtS требует масштабного расширения модели (720K – 1M параметров) для достижения конкурентоспособной производительности (AR от $-2.4\%$ до $-2.0\%$), но значительно деградирует после разреженного обучения (удаление 96–97\% весов) до AR = $-6.5\%$. Эти результаты показывают, что стратегии чистого масштабирования и последующего разреженного обучения не могут сравниться с методами, учитывающими архитектуру, что подчёркивает необходимость сочетания проектируемых многозадачных архитектур с автоматическим обнаружением подсетей для эффективного сжатия многозадачных моделей.

\textbf{Влияние ёмкости задач-специфичных декодеров}. Результаты экспериментов с «жёстким» разделением параметров (Таблица~\ref{tab:c_x}) показывают, что конфигурации с недостаточным разделением ($c_1$--$c_3$) формируют зашумлённые представления, которые не могут быть эффективно обработаны даже относительно крупными декодерами. Основной целью при этом остаётся достижение эффективности многозадачной модели по параметрам на уровне однозадачной модели при максимизации AR. Для решения этой задачи при сохранении компактности исследуются конфигурации $c_5$--$c_8$ со стратегически уменьшенными размерами декодеров, что ограничивает общее число параметров приблизительно 30K, соответствуя размерам однозадачных моделей (столбец \textbf{HS+RD} в Таблице~\ref{tab:c_x}).

Данный подход показывает значительно более высокую производительность по сравнению с наивным «жёстким» разделением в архитектуре $c_8$: конфигурация $c_5$ со сжатыми декодерами (30K параметров) достигает AR = $-3.9\%$, что существенно лучше, чем AR = $-7.0\%$ для конфигурации $c_8$ с декодерами по умолчанию (30.7K параметров). Тем не менее, архитектуры, спроектированные вручную, все равно уступают автоматически обнаруженным многозадачным подсетям с использованием алгоритма MTL-LTH, который находит более оптимальные паттерны весов. Кроме того, наблюдается устойчивая монотонная зависимость между AR и степенью разделения: производительность систематически ухудшается по мере увеличения совместного использования параметров. Эти результаты демонстрируют, что стратегическое балансирование архитектуры — оптимизация глубины разделения при разумном сокращении сложности декодеров — позволяет строить высокоэффективные по параметрам многозадачные модели без значительной потери точности.

В целом, полученные результаты подчёркивают критическую важность комбинации ручного проектирования архитектурных ограничений с автоматическим обнаружением подсетей через MTL-LTH. С одной стороны, чисто ручные подходы не могут сравниться по производительности с алгоритмически оптимизированными разреженными архитектурами. С другой стороны, исключительная опора на автоматические алгоритмы гипотезы «лотерейного билета» также оказывается недостаточной при их применении к неудачным многозадачным архитектурам. Эффективной стратегией оказывается синергетический подход, который использует архитектурные априорные знания для установления эффективных паттернов разделения, которые затем уточняются с помощью автоматических методов разреженного обучения для достижения максимальной производительности и эффективности.









\section{Ограничения метода построения архитектуры компактной многозадачной нейронной сети на основе комбинации неструктурированного разреженного обучения и комбинаторно-оптимизационной настройки разделяемых параметров} \label{sec:mtl_lth_limit}

Предложенный в главе~\ref{chapt5} метод построения архитектуры компактной многозадачной нейронной сети, основанный на комбинации иерархического многозадачного обучения и гипотезы «лотерейного билета», был разработан и экспериментально валидирован на конкретном наборе задач и архитектурных конфигурациях. Как и в случае с алгоритмами обучения, представленными в главе 3, полученные результаты требуют осторожной интерпретации при попытке их обобщения на другие условия.

Оптимальная глубина разделения параметров, установленная в экспериментах, может существенно изменяться при переходе к другим наборам задач, комбинациям задач или архитектурам нейронных сетей. В рамках настоящего исследования было показано, что для набора задач аудиоклассификации (определение пола, возраста и распознавание речевых команд) наиболее эффективной является конфигурация $c_4$ с четырьмя общими слоями. Однако, как следует из результатов работ \cite{standley2020tasks,fifty2021efficiently}, степень синергии между задачами и, следовательно, оптимальная глубина разделения параметров зависят от семантической близости задач, их сложности, объёма доступных данных и архитектурных особенностей модели. Для других комбинаций задач, например, между задачами контекстуальной характеризации (ASC и SED) или между задачами разных уровней предложенной таксономии, оптимальная глубина может оказаться иной. Более того, при изменении архитектуры базовой сети (например, при использовании трансформеров вместо CNN или при изменении общего числа слоёв $L$) результаты могут отличаться, и предложенный пайплайн требует повторного проведения экспериментов по выбору глубины разделения для каждой новой архитектурной конфигурации.

Применение неструктурированного разреженного обучения, лежащего в основе метода MTL-LTH, создаёт разреженность на уровне отдельных весов. Как уже отмечалось в разделе~\ref{sec:exp_hmtl_lth} при обсуждении метрики OPS, такая разреженность не обеспечивает прямого ускорения вычислений на стандартных процессорах, оптимизированных для плотных матричных операций. Для достижения реального выигрыша в производительности необходима специализированная поддержка разреженных операций: либо на уровне аппаратного обеспечения (например, специализированные ускорители для разреженных нейронных сетей), либо на уровне программного обеспечения (библиотеки, поддерживающие эффективные форматы хранения разреженных тензоров, такие как CSR, CSC или COO, а также специализированные реализации операций для разреженных матриц). В отсутствие такой поддержки сокращение числа активных параметров не приводит к уменьшению времени инференса, поскольку вычисления по-прежнему выполняются с использованием плотных представлений. В рамках настоящего исследования не проводилась оценка реального ускорения на целевых устройствах, и выводы о вычислительной эффективности метода MTL-LTH основаны исключительно на теоретической оценке числа операций.

Эксперименты по оценке предложенного метода ограничены архитектурами свёрточных нейронных сетей. Возможность переноса метода на рекуррентные или трансформерные архитектуры остаётся открытым вопросом, требующим дополнительных исследований.

В работе использовалась конкретная стратегия разреженного обучения — неструктурированное величинное разреженное обучение, применённый после обучения модели с последующим дообучением. Существуют альтернативные стратегии разреженного обучения, которые могут давать иные результаты как с точки зрения сохранения точности, так и с точки зрения аппаратной эффективности. Сравнительный анализ этих стратегий в контексте многозадачного обучения остаётся за рамками настоящей работы.

Таким образом, полученные в главе~\ref{chapt5} результаты следует рассматривать как демонстрацию работоспособности и эффективности предложенного подхода в конкретных условиях. Перспективными направлениями для будущих исследований являются: (1) экспериментальная проверка метода на более широком наборе задач и архитектур; (2) исследование влияния различных стратегий разреженного обучения на качество и компактность многозадачных моделей; (3) оценка производительности на реальных встраиваемых устройствах с учётом поддержки разреженных операций.












\section*{Выводы по главе~\ref{chapt5}} \label{intro_conclusions}
\addcontentsline{toc}{section}{\protect\numberline{}Выводы по главе~\ref{chapt5}}

В главе~\ref{chapt5} был разработан и исследован метод построения архитектуры компактной многозадачной нейронной сети, основанный на синергии принципов иерархического многозадачного обучения (HMTL), гипотезы «лотерейного билета» (LTH) и целенаправленного проектирования архитектуры.

Основные результаты и выводы главы следующие:

\begin{enumerate}
    \item \textbf{Проведён критический анализ существующих методов.} Показано, что классические подходы к иерархическому многозадачному обучению либо требуют априорного знания иерархии задач, либо являются ресурсоёмкими для её автоматического определения. Методы сжатия на основе гипотезы «лотерейного билета», применённые к многозадачному обучению, часто выбирают веса в глубоких слоях общего кодировщика, что приводит к возникновению интерференции между задачами.

    \item \textbf{Экспериментально установлена ключевая зависимость эффективности многозадачного обучения от глубины разделения параметров.} На примере задач аудиоклассификации (определение пола, возраста, распознавание речевых команд) подтверждено, что существует оптимальная глубина общего кодировщика ($c_4$ для исследованного набора задач), максимизирующая позитивный трансфер и минимизирующая интерференцию. Отклонение от этого оптимума в сторону как меньшего, так и большего числа общих слоёв ведёт к существенной деградации точности модели.

    \item \textbf{Предложена и обоснована комбинированная стратегия построения архитектуры.} Основная идея метода заключается в том, что оптимальная иерархия разделения параметров может быть автоматически выявлена путём применения неструктурированного прунинга (по типу гипотезы «лотерейного билета») к предварительно спроектированной многозадачной архитектуре с контролируемой глубиной общего кодировщика. Такой подход сочетает преимущества архитектурных априорных знаний (задание контекста разделения) и адаптивности алгоритмического поиска «выигрышного билета».

    \item \textbf{Экспериментально доказана эффективность предложенного метода.} Сравнение различных стратегий (LT4REC, Prefix Sharing, Large-to-Small, MTL-LTH) показало, что метод \textbf{MTL-LTH}, применённый к архитектуре с близкой к наиболее эффективной глубиной разделения ($c_4$, $c_5$), достигает наилучшего баланса между компактностью и точностью. Данный метод обеспечивает минимальное снижение точности (Accuracy Reduction = $-1.3\%$) при сохранении общего числа активных параметров на уровне однозадачной модели ($\approx 30$K), что превосходит результаты как чисто эвристических, так и альтернативных алгоритмических подходов.

    \item \textbf{Установлена синергия ручного проектирования и автоматической оптимизации.} Результаты главы демонстрируют, что ни чисто ручное проектирование архитектуры, ни слепое применение алгоритмов поиска разреженной подсети к неудачной базовой архитектуре не приводят к оптимальному результату. Наибольшая эффективность достигается при их комбинации: первоначальное задание структуры (глубины общего кодировщика и ёмкости декодеров) для создания благоприятных условий синергии, с последующей автоматической тонкой настройкой паттерна разделения весов с помощью разреженного обучения.

    \item \textbf{Сформулирован практический вывод для разработки компактных многозадачных архитектур.} Разработанный метод представляет собой конкретный инженерный пайплайн: (1) анализ синергии задач и предварительный выбор диапазона глубины общего кодировщика, (2) обучение многозадачной модели с выбранной архитектурой, (3) применение неструктурированного величинного разреженного обучения и дообучения полученной подсети. Этот пайплайн позволяет автоматически синтезировать компактную иерархическую сеть, эффективно использующую параметры для решения нескольких задач, и является решением поставленной проблемы построения архитектуры для условий ограниченных вычислительных ресурсов.
\end{enumerate}

Таким образом, в главе~\ref{chapt5} предложен и валидирован метод, который преодолевает ключевые недостатки классических подходов к иерархическому многозадачному обучению и гипотезе «лотерейного билета» за счёт их комбинации. Полученные результаты подтверждают гипотезу о том, что автоматическое построение эффективной иерархической структуры разделения параметров возможно на основе комбинации контролируемого архитектурного шаблона и последующей комбинаторно-оптимизационной настройки методом неструктурированного разреженного обучения.
```

## Dissertation/introduction.tex

```latex
\chapter*{Введение}							% Заголовок
\addcontentsline{toc}{chapter}{Введение}	% Добавляем его в оглавление

\renewcommand{\actuality}{}
\renewcommand{\aim}{\textbf{Целью}}
\renewcommand{\tasks}{\textbf{задачи}}
\renewcommand{\defpositions}{\textbf{Основные положения, выносимые на~защиту:}}
\renewcommand{\novelty}{\textbf{Научная новизна}}
\newcommand{\influence}{\textbf{Научная и практическая значимость}}
\renewcommand{\reliability}{\textbf{Степень достоверности}}
\renewcommand{\probation}{\textbf{Апробация работы.}}
\renewcommand{\contribution}{\textbf{Личный вклад}}
\renewcommand{\compliance}{\textbf{Соответствие паспорту специальности.}}

\input{common/characteristic} % Характеристика работы по структуре во введении и в автореферате не отличается (ГОСТ Р 7.0.11, пункты 5.3.1 и 9.2.1), потому её загружаем из одного и того же внешнего файла, предварительно задав форму выделения некоторым параметрам

\textbf{Объем и структура работы.} Диссертация состоит из~введения, четырёх глав, заключения и~двух приложений.
%% на случай ошибок оставляю исходный кусок на месте, закомментированным
%Полный объём диссертации составляет  \ref*{TotPages}~страницу с~\totalfigures{}~рисунками и~\totaltables{}~таблицами. Список литературы содержит \total{citenum}~наименований.
%
Полный объём диссертации составляет \formbytotal{TotPages}{страниц}{у}{ы}{} 
с~\formbytotal{totalcount@figure}{рисунк}{ом}{ами}{ами}
и~\formbytotal{totalcount@table}{таблиц}{ей}{ами}{ами}. Список литературы содержит  
\formbytotal{citenum}{наименован}{ие}{ия}{ий}.

```


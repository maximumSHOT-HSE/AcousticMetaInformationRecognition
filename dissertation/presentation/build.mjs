import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL,fileURLToPath} from 'node:url';
const ROOT=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'../..');
const WORK=path.join(ROOT,'dissertation/presentation');
const TMP=path.join(WORK,'.build');
const SKILL='/home/shot/.codex/plugins/cache/openai-primary-runtime/presentations/26.905.11957/skills/presentations';
const RT='/home/shot/.cache/codex-runtimes/codex-primary-runtime/dependencies';
process.env.RUNTIME_NODE_MODULES=path.join(RT,'node/node_modules');
process.env.RUNTIME_NODE=path.join(RT,'node/bin/node');
process.env.RUNTIME_BIN_DIR=path.join(RT,'bin/override');
const req=createRequire(path.join(process.env.RUNTIME_NODE_MODULES,'__runtime__.cjs'));
const {Presentation,PresentationFile}=await import(pathToFileURL(req.resolve('@oai/artifact-tool')).href);
const {finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(path.join(SKILL,'container_tools/artifact_tool_utils.mjs')).href);
await fs.mkdir(TMP,{recursive:true});await fs.mkdir(path.join(WORK,'output'),{recursive:true});
const p=Presentation.create({slideSize:{width:1280,height:720}});
const C={ink:'#143144',teal:'#087E8B',muted:'#526773',light:'#EAF2F3',red:'#A73B40',white:'#FFFFFF'};
const outlines=[];
function text(s,str,x,y,w,h,size=28,color=C.ink,bold=false,font='Arial'){
 const sh=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 sh.text=str;sh.text.style={typeface:font,fontSize:size,color,bold,autoFit:'none',wrap:'word',insets:{left:0,right:0,top:0,bottom:0}};return sh;
}
function slide(title,source='',note='',dark=false){
 const s=p.slides.add();s.background.fill=dark?C.ink:C.white;const n=p.slides.items.length;
 text(s,title,64,42,1152,105,44,dark?C.white:C.ink,true);
 text(s,String(n).padStart(2,'0'),1170,674,46,26,18,dark?'#C6D6DC':C.muted);
 s.speakerNotes.textFrame.setText(note+'\n\nИсточники: '+source);
 outlines.push({slide:n,title,source,note});return s;
}
function para(s,str,y=170,h=160,size=30,x=64,w=1152,color=C.ink,bold=false){text(s,str,x,y,w,h,size,color,bold);}
function items(s,arr,{x=64,y=170,w=1152,size=28,gap=98,h=82,color=C.ink}={}){
 arr.forEach((v,i)=>text(s,v,x,y+i*gap,w,h,size,color));
}
function label(s,str,y=625,color=C.teal){text(s,str,64,y,1130,44,24,color,true);}
function formula(s,str,y=230,size=36,x=64,w=1152){text(s,str,x,y,w,76,size,C.teal,false,'DejaVu Sans');}
async function image(s,file,x,y,w,h){s.images.add({blob:new Uint8Array(await fs.readFile(path.join(ROOT,'dissertation/images',file))),contentType:'image/png',alt:file,fit:'contain',position:{left:x,top:y,width:w,height:h}});}
function table(s,values,{x=64,y=190,w=1152,h=330,widths,font=25}={}){
 const tb=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,values,columnWidths:widths});
 for(let i=0;i<values.length;i++)for(let j=0;j<values[0].length;j++){
  const c=tb.getCell(i,j);c.fill=i===0?C.light:C.white;c.text.style={typeface:'Arial',fontSize:font,color:C.ink,bold:i===0};
 }
 return tb;
}
const M1='dissertation/Dissertation/research/method1_experiments.tex';
const M2='dissertation/Dissertation/research/method2_experiments.tex';
const M3='dissertation/Dissertation/research/method3_experiments.tex';
const CHAR='dissertation/common/characteristic.tex';
// 01
{
 const s=p.slides.add();s.background.fill=C.ink;
 text(s,'УНИВЕРСИТЕТ ИТМО',64,44,1000,40,25,'#B5DCE0',true);
 text(s,'Распознавание метаинформации\nв задаче автоматического\nраспознавания речи',64,145,1140,235,58,C.white,true);
 text(s,'Сурков Максим Константинович',64,440,1140,48,32,C.white);
 text(s,'Научный руководитель: Романенко Алексей Николаевич, к. т. н.',64,503,1140,58,25,'#D2E0E6');
 text(s,'1.2.1 Искусственный интеллект и машинное обучение\nСанкт-Петербург, 2026',64,605,1140,65,23,'#D2E0E6');
 s.speakerNotes.textFrame.setText('Тема и сведения о работе приведены по титульным данным диссертации.\nИсточник: dissertation/common/data.tex');
 outlines.push({slide:1,title:'Титульный лист',source:'dissertation/common/data.tex'});
}
// 02
{
 const s=slide('Актуальность компактного аудиоанализа',CHAR,'Общая проблема работы объединяет все три положения. Полноценный ASR не входит в экспериментальные задачи. Преимущества локальной обработки следует отличать от измеренной энергоэффективности конкретной модели.');
 para(s,'Одна запись содержит сведения о дикторе, речевой команде и окружающей акустической среде.',165,100,34);
 items(s,['Крупные модели требуют значительных ресурсов памяти и вычислений.','Облачная обработка зависит от связи и требует передачи аудиоданных.','Несколько независимых моделей дублируют вычисление общих признаков.'],{y:300,gap:90,h:76,size:28});
 label(s,'Исследуемое решение: одна компактная сеть для пяти задач',605);
}
// 03
{
 const s=slide('Объект и предмет исследования',CHAR,'Объект соответствует процессам и системам распознавания аудиометаинформации. Предмет описывает разрабатываемые способы построения и обучения моделей.');
 text(s,'Объект',64,174,300,50,32,C.teal,true);
 para(s,'Системы распознавания аудиометаинформации с использованием глубоких нейронных сетей при ограниченных вычислительных ресурсах.',235,140,31);
 text(s,'Предмет',64,413,300,50,32,C.teal,true);
 para(s,'Методы построения, оптимизации и многозадачного обучения компактных нейронных сетей для распознавания аудиометаинформации.',475,140,31);
 label(s,'GC — пол, AC — возраст, SCR — команды, ASC — сцена, SED — события',625,C.muted);
}
// 04
{
 const s=slide('Цель и задачи исследования',CHAR,'Пять исследовательских задач сокращены без изменения смысла. Цель относится к построению одной компактной модели для одновременного распознавания разных типов аудиометаинформации.');
 para(s,'Целью работы является создание компактной многозадачной нейронной сети, способной одновременно распознавать аудиометаинформацию различных типов в условиях ограниченных вычислительных ресурсов.',155,140,30);
 items(s,['1. Проанализировать аудиозадачи и способы построения компактных сетей.','2. Разработать оптимизацию отдельной модели на примере SED.','3. Разработать совместное обучение SED и ASC при раздельной разметке.','4. Разработать выбор общих и специализированных параметров сети.','5. Экспериментально оценить подходы и сопоставить их с альтернативами.'],{y:300,gap:63,h:58,size:25});
}
// 05
{
 const s=slide('Положения, выносимые на защиту',CHAR,'Краткие формулировки. Полные формулировки каждого положения приведены на слайдах 9, 14 и 20.');
 items(s,['Multi-head GRU\nДекомпозиция рекуррентного SED-декодера на параллельные компактные GRU.','Cross Mean Teacher\nПереиспользование данных одной задачи для обучения другой посредством дистилляции.','MTL-LTH\nВыбор общей глубины сети с последующим разреживанием и дообучением.'],{y:170,gap:146,h:124,size:30});
}
// 06
{
 const s=slide('Научная новизна',CHAR,'Новизна сформулирована как конкретные разработанные подходы. Презентация не заявляет приоритет «впервые», который потребовал бы отдельного доказательства.');
 items(s,['Структурная декомпозиция GRU при контроле суммарной размерности скрытого состояния.','Межзадачная дистилляция на данных с раздельной разметкой через усреднённого учителя.','Двухэтапный выбор структуры: ограниченный поиск числа общих слоёв и уточнение сохраняемых связей.'],{y:180,gap:145,h:115,size:31});
}
// 07
{
 const s=slide('Теоретическая и практическая значимость',CHAR,'Параметры и MACs характеризуют компактность и теоретические вычисления. Работа не содержит измерений задержки или энергопотребления на целевом устройстве.');
 text(s,'Теоретическая значимость',64,170,1100,48,32,C.teal,true);
 para(s,'Связь ёмкости декодера, межзадачного переноса и структуры общих параметров в компактной сети.',235,120,31);
 text(s,'Практическая значимость',64,405,1100,48,32,C.teal,true);
 para(s,'Подходы к сокращению размера аудиомоделей и объединению нескольких функций анализа звука в одной сети.',470,120,31);
 label(s,'Применение на устройстве требует отдельной проверки памяти и задержки',625,C.muted);
}
// 08
{
 const s=slide('Критерии эффективности','dissertation/Dissertation/research/protocol.tex','AR определяется через худшее относительное изменение метрики задачи против соответствующей однозадачной модели. Рост AR полезен, но частные метрики также обязательны. Для ASC исходная серия использует accuracy, дополнительная серия macro-F1.');
 formula(s,'AR = 100 · minₜ [ qₜ / qₜ(STL) − 1 ]',175,38);
 para(s,'qₜ — метрика задачи в MTL, qₜ(STL) — её однозадачный ориентир.\nЧем выше Accuracy Reduction, тем лучше общий результат.',275,100,27);
 items(s,['Меньший размер при сохранении качества каждой задачи.','Более высокое качество при сопоставимом размере.'],{y:420,gap:75,h:65,size:29});
 label(s,'Ресурсы: число параметров и число операций умножения с накоплением (MACs)',620,C.muted);
}
// 09
{
 const s=slide('Положение 1. Multi-head GRU',CHAR,'Полная формулировка первого положения соответствует диссертации. Следующие слайды раскрывают конструкцию, математическую сложность и результат SED.',true);
 para(s,'Метод оптимизации GRU-декодера для SED на основе его структурной декомпозиции на параллельные компактные блоки с уменьшенной размерностью скрытого состояния.',195,240,36,64,1152,C.white);
 para(s,'Проверяемый эффект: сокращение числа параметров и вычислений при сохранении качества.',495,120,30,64,1152,'#B5DCE0');
}
// 10
{
 const s=slide('Архитектура многоголового декодера',M1+'; dissertation/images/kgru.png','Один и тот же вход D подаётся на k независимых GRU. Размерность каждой головы H/k. Выходы конкатенируются, общая ширина H сохраняется. Это не self-attention.');
 await image(s,'kgru.png',64,170,690,445);
 items(s,['k независимых GRU получают общие признаки CNN.','Каждая голова формирует H/k признаков.','Конкатенация сохраняет общую ширину H.'],{x:805,y:200,w:405,gap:130,h:105,size:27});
}
// 11
{
 const s=slide('Параметрическая сложность Multi-head GRU','dissertation/Dissertation/part2.tex','Формулы выведены для одного слоя и одного направления GRU с входом D и суммарной скрытой размерностью H. Учитываются два набора смещений. Полная CRNN может иметь несколько слоёв и направлений. Преимущество относится к рекуррентной квадратичной составляющей, а не к гарантированному k-кратному сжатию всей сети.');
 para(s,'D — размер входа, H — суммарная скрытая размерность, k — число GRU',155,50,25);
 formula(s,'P₁ = 3DH + 3H² + 6H',225,37);
 formula(s,'Pₖ = 3DH + 3H²/k + 6H',310,37);
 formula(s,'MACsₖ ≈ 3DH + 3H²/k   на один временной шаг',390,31);
 para(s,'При фиксированных D и H квадратичная рекуррентная часть уменьшается в k раз. Входные проекции сохраняют суммарный размер.',505,110,30);
 label(s,'Формулы относятся к одному слою и одному направлению GRU',635,C.muted);
}
// 12
{
 const s=slide('SED: уменьшение размера с улучшением качества',M1+'; таблица tab:exp_res','Данные исходного исследования DESED. CNN-кодировщик семейства M5 фиксирован, число голов меняется. Снижение параметров (5−3.2)/5=36%. Прирост F1 62.53−61.07=1.46 процентного пункта.');
 table(s,[['Декодер','Параметры, млн','F₁, %','PSDS'],['Одна GRU','5,0','61,07','0,4905'],['Восемь GRU','3,2','62,53','0,4979']],{y:190,h:230,widths:[350,285,235,282],font:28});
 text(s,'−36% параметров',64,465,560,65,43,C.teal,true);
 text(s,'+1,46 п. п. по F₁',665,465,550,65,43,C.teal,true);
 para(s,'Кодировщик сохранён. Меняется организация рекуррентного декодера.',570,65,28);
}
// 13
{
 const s=slide('SED: сравнение при одинаковом размере',M1+'; таблица tab:exp_res_smaller_hs','Таблица исходного сравнения уменьшенной одноголовой GRU и многоголового варианта. В серии M2(8) F1=58.84. Не смешивать с таблицами других серий. PSDS в сопоставлении 1.9M составляет 0.4980. Преимущество не наблюдается в самом малом рассмотренном размере.');
 table(s,[['Размер, млн','Одна GRU: F₁, %','Восемь GRU: F₁, %'],['1,1','60,33','58,84'],['1,9','59,94','60,39'],['3,2','61,51','62,53']],{y:185,h:290,widths:[280,435,437],font:28});
 para(s,'При 3,2 млн параметров прирост F₁ составляет 1,02 п. п.\nДля 1,1 млн параметров преимущество не сохраняется.',520,110,30);
}
// 14
{
 const s=slide('Положение 2. Cross Mean Teacher',CHAR,'Второе положение посвящено межзадачной дистилляции, а не FreezeMTL. Исходная проверка использует SED и ASC.',true);
 para(s,'Алгоритм совместного обучения SED и ASC в компактной сети, использующий предсказания усреднённого учителя на данных, не размеченных для соответствующей целевой задачи.',190,235,36,64,1152,C.white);
 para(s,'Данные одной задачи становятся дополнительным обучающим сигналом для другой.',490,120,30,64,1152,'#B5DCE0');
}
// 15
{
 const s=slide('Раздельная разметка данных SED и ASC','dissertation/Dissertation/research/method2_algorithm.tex','ASC предсказывает класс сцены для записи. SED предсказывает классы событий во времени. Матрица показывает отсутствие перекрёстной истинной разметки. Отсутствующую разметку не следует интерпретировать как отсутствие событий.');
 table(s,[['Данные','Разметка ASC','Разметка SED'],['Набор ASC','Есть','Нет'],['Набор SED','Нет','Есть']],{y:180,h:240,widths:[390,380,382],font:30});
 para(s,'Учитель предсказывает отсутствующую метку задачи.\nСтудент согласует с ним свой выход на той же записи.',470,120,32);
 label(s,'ASC описывает сцену целиком, SED локализует события во времени',625,C.muted);
}
// 16
{
 const s=slide('Усреднённый учитель','dissertation/Dissertation/research/method2_algorithm.tex; dissertation/images/mean_teacher_algo.png','Параметры учителя обновляются экспоненциальным усреднением весов студента. Учитель не получает градиент. Иллюстрация показывает принцип сглаживания, а не фиксированные коэффициенты данной конфигурации.');
 formula(s,'θ̄(s) = α θ̄(s−1) + (1−α) θ(s)',170,37);
 para(s,'θ — параметры студента, θ̄ — параметры учителя.\nУчитель не получает градиенты.\nУсреднение стабилизирует целевые предсказания.',265,125,30);
 await image(s,'mean_teacher_algo.png',95,410,1090,205);
}
// 17
{
 const s=slide('Межзадачная функция согласования','dissertation/Dissertation/research/method2_algorithm.tex','Направление i→j означает данные исходной задачи i и выход целевой задачи j, i≠j. Lsup использует истинную разметку, Lcross — фиксированные для дифференцирования предсказания учителя. Для SED расстояние вычисляется по покадровым вероятностям, для классификации — по распределениям классов.');
 formula(s,'Lᵢ→ⱼ = (1/|Bᵢ|) ∑ₓ∈Bᵢ ‖pⱼ(x;θ) − pⱼ(x;θ̄)‖²',175,32);
 formula(s,'L = Lₛᵤₚ + λ(s) ∑ᵢ≠ⱼ Lᵢ→ⱼ',300,36);
 para(s,'i — задача с разметкой текущих данных.\nj — другая задача без разметки на этих данных.\nλ(s) — вес функции согласования.',415,130,29);
 label(s,'Учитель формирует обучающий сигнал, но не гарантирует его правильность',620,C.muted);
}
// 18
{
 const s=slide('SED и ASC: роль способа оптимизации',M2+'; таблица tab:mtl_results','Метрики: accuracy ASC и событийная F1 SED, обе в процентах. CrossHardMTL улучшает обе задачи против HardMTL. CrossSoftMTL не превосходит SoftMTL. Все строки данной таблицы имеют 633.5K параметров и 43.2M MACs по исходной серии. Результаты FreezeMTL не приписываются Cross Mean Teacher.');
 table(s,[['Подход','ASC accuracy, %','SED F₁, %'],['SoftMTL','37,59','39,08'],['CrossSoftMTL','36,64','39,03'],['HardMTL','40,92','39,05'],['CrossHardMTL','42,30','39,96']],{y:180,h:330,widths:[460,360,332],font:28});
 para(s,'При поочерёдной оптимизации: +1,38 п. п. для ASC\nи +0,91 п. п. для SED относительно HardMTL.',545,85,29);
}
// 19
{
 const s=slide('Cross Mean Teacher на четырёх задачах','dissertation/Dissertation/research/cross_multitask.tex; dissertation/results_sources.json','Дополнительная серия использует совместную оптимизацию и macro-F1 ASC. Все метрики относятся к одному состоянию, выбранному по максимуму AR. Источники: gender_age_cmd_asc и cross/gender_age_cmd_asc. Обе сети содержат 79808 параметров. Не сравнивать абсолютные значения ASC с accuracy на предыдущем слайде.');
 table(s,[['Подход','GC, %','AC, %','SCR, %','ASC F₁, %','AR, %'],['MTL','94,80','64,31','91,32','47,17','−4,33'],['MTL и CMT','95,79','62,94','92,27','46,44','−6,35']],{y:185,h:230,widths:[310,156,156,156,204,170],font:25});
 para(s,'Улучшаются GC и SCR. Ухудшаются AC и ASC.\nОбщий критерий AR снижается.',470,120,32);
 label(s,'Положительный перенос на отдельные задачи не даёт общего выигрыша',625,C.muted);
}
// 20
{
 const s=slide('Положение 3. MTL-LTH',CHAR,'Третий подход первоначально разработан и оценён на GC, AC и SCR. Перенос выбора общей глубины на пять задач рассматривается отдельно. Классический LTH связан с начальной инициализацией, здесь используется вариант с дообучением сохранённых весов.',true);
 para(s,'Метод автоматизированной оптимизации компактной многозадачной сети на основе ограниченного поиска структуры общих параметров с последующим разреживанием и дообучением.',185,245,36,64,1152,C.white);
 para(s,'Исходная постановка: определение пола, возраста и распознавание речевых команд.',485,130,30,64,1152,'#B5DCE0');
}
// 21
{
 const s=slide('Выбор глубины общего кодировщика','dissertation/Dissertation/research/method3_algorithm.tex; dissertation/images/mtl_lth_algo_stage_1.png','Вместо произвольного дерева ветвлений используется семейство с общей начальной частью и одной границей разделения. D_t,d — специализированное продолжение и выход задачи t. Иллюстрация из диссертации показывает перенос границы общей части.');
 await image(s,'mtl_lth_algo_stage_1.png',82,160,300,475);
 formula(s,'fₜ(x) = Dₜ,ᵈ(Eᵈ(x))',190,35,455,730);
 formula(s,'d* = arg max ARval(θᵈ),  d ∈ D',305,34,455,730);
 para(s,'D — разрешённые границы между слоями.\nКандидат выбирается по AR на проверочной выборке.\nЧисло кандидатов линейно по числу границ.',430,170,29,455,730);
}
// 22
{
 const s=slide('Разреживание выбранной структуры','dissertation/Dissertation/research/method3_algorithm.tex; dissertation/images/mtl_lth_algo_2.png','Бинарная маска обнуляет часть весов. После разреживания дообучаются сохранённые веса без обязательного возврата к начальной инициализации. После архитектурного разделения независимые глубокие ветви не становятся общими из-за маски. Неструктурированный pruning не гарантирует ускорения на плотном backend.');
 await image(s,'mtl_lth_algo_2.png',82,160,320,475);
 formula(s,'θsparse = m ⊙ θdense',190,34,455,730);
 formula(s,'mᵢ ∈ {0,1}',290,34,455,730);
 para(s,'Маска уточняет сохраняемые связи.\nСохранённые веса дообучаются.\nГлубокие ветви остаются независимыми.',410,180,29,455,730);
}
// 23
{
 const s=slide('GC, AC и SCR: влияние общей глубины',M3+'; таблица tab:c_x','Показаны значения AR плотных моделей HS для c1…c8. Четыре общих слоя дают −1.3% при 63K параметров. MTL-LTH c4 сохраняет −1.3% при 30K активных параметров. Снижение (63−30)/63=52.38%. Это число активных весов, а не сокращение плотных тензоров или измеренное ускорение.');
 const ch=s.charts.add('line',{position:{left:64,top:178,width:785,height:410},categories:['1','2','3','4','5','6','7','8'],series:[{name:'AR плотной модели, %',values:[-4.7,-3.4,-1.4,-1.3,-2.1,-3,-3,-7],line:{fill:C.teal,width:3},marker:{symbol:'circle',size:8}}],hasLegend:false,lineOptions:{smooth:false},xAxis:{textStyle:{fontSize:23,color:C.ink}},yAxis:{title:'Accuracy Reduction, %',min:-8,max:0,majorUnit:2,numberFormatCode:'0.0',textStyle:{fontSize:22,color:C.ink}},dataLabels:{showValue:true,position:'outEnd',textStyle:{fontSize:20,color:C.ink}},chartFill:C.white,plotAreaFill:C.white});
 applyPresentationChartFont(ch,{fontFamily:'Arial'});
 text(s,'Число общих слоёв',290,605,450,40,23,C.ink);
 text(s,'Четыре общих слоя',900,195,305,85,30,C.ink,true);
 text(s,'63 тыс.\nпараметров',900,305,305,95,35,C.teal,true);
 text(s,'После MTL-LTH:\n30 тыс. активных\nпри том же AR −1,3%',900,435,305,145,28,C.ink);
}
// 24
{
 const s=slide('GC, AC и SCR: сравнение разреженных моделей',M3+'; таблица tab:pruning','Приведены выбранные строки исходной таблицы. MTL-LTH c4: AR −1.3%, 30K; LT4REC c4 at 60%: −9.3%, 28.7K; Prefix Sharing 5 shared layers: −20.5%, 30.7K; Large-to-Small initial720K: −6.5%, 30.5K. Число параметров активно после разреживания. Старый прокси-столбец OPS исключён из диссертации и презентации.');
 table(s,[['Подход','Активные параметры, тыс.','AR, %'],['MTL-LTH, c₄','30,0','−1,3'],['LT4REC, c₄','28,7','−9,3'],['Prefix Sharing','30,7','−20,5'],['Large-to-Small','30,5','−6,5']],{y:185,h:340,widths:[450,450,252],font:27});
 para(s,'Выбор общей глубины и последующее разреживание\nсохраняют качество выбранной плотной модели.',555,80,29);
}
// 25
{
 const s=slide('Перенос выбора общей глубины на пять задач','dissertation/Dissertation/research/sharing_depth_five_tasks.tex; dissertation/results_sources.json','Плотные модели, без утверждения о результате полного MTL-LTH. Сеть с одним общим слоем имеет более высокий AR, но более высокую вычислительную сложность. MACs для стандартного входа 1000×64 и однократного общего кодировщика.');
 table(s,[['Общие слои','Параметры, млн','MACs, млн','AR, %'],['1','2,156','1013,65','−8,28'],['2','2,140','759,63','−9,25'],['3','2,124','696,13','−10,16'],['4','2,108','664,38','−8,80']],{y:180,h:330,widths:[300,300,300,252],font:27});
 para(s,'Подходящая глубина зависит от состава задач.\nБолее раннее разделение повышает число операций.',535,80,30);
 text(s,'MACs: вход 1000 × 64, однократное вычисление общей части',64,628,1130,38,22,C.muted);
}
// 26
{
 const s=slide('Совместное применение в пятизадачной сети','dissertation/Dissertation/research/five_task_results.tex; dissertation/results_sources.json','Все строки имеют четыре общих слоя и используют совместную оптимизацию. Оценивается обучаемая сеть. GC, AC, SCR — accuracy, ASC — macro-F1, SED — event-F1. Порядок строк и источники: gender_age_cmd_asc_sed; gender_age_cmd_asc_sed.8_heads; cross/gender_age_cmd_asc_sed; cross/gender_age_cmd_asc_sed.8_heads. Многоголовый вариант шире: 256 вместо208 суммарных скрытых признаков. Нет двухзадачного сочетания.');
 para(s,'MH-GRU — многоголовый GRU, CMT — Cross Mean Teacher\nМетрики качества и AR в процентах',156,70,24);
 table(s,[['Подход','GC','AC','SCR','ASC F₁','SED F₁','AR'],['MTL','95,63','63,26','92,84','45,03','57,73','−8,80'],['MTL и MH-GRU','95,38','62,98','92,62','44,46','57,20','−9,83'],['MTL и CMT','95,30','62,12','92,09','44,90','57,66','−8,92'],['MTL, MH-GRU и CMT','95,50','61,07','91,58','44,01','56,27','−11,11']],{y:240,h:265,widths:[350,130,130,130,145,145,122],font:24});
 para(s,'При сочетании все пять метрик ниже обычной MTL.\nРазмер многоголового варианта выше: 2,187 против 2,108 млн.',548,95,28);
}
// 27
{
 const s=slide('Интерпретация отсутствия общего выигрыша','dissertation/Dissertation/research/five_task_results.tex','Ёмкость общей части — рабочая гипотеза, не доказанная единственная причина. Дополнительные параметры специализированной SED-головы не означают расширение общего кодировщика. Возможны также влияние распределений, учителя и оптимизации. Расширение модели может выйти за выбранный класс компактных сетей.');
 text(s,'Рабочая гипотеза',64,170,1140,50,32,C.teal,true);
 para(s,'Компактному общему представлению может не хватать ёмкости для неоднородных задач и дополнительных ограничений согласования.',235,130,33);
 items(s,['Различия данных, ошибки учителя и оптимизация также могут влиять на результат.','Увеличение общего кодировщика требует отдельного исследования размера и количества операций.'],{y:425,gap:103,h:88,size:28});
}
// 28
{
 const s=slide('Итоги исследования','dissertation/common/concl.tex','Цель создания одной компактной сети реализована в части совместного распознавания пяти типов аудиометаинформации. Качество всех однозадачных ориентиров не сохранено. Исследованные комбинации не дали общего выигрыша. Для внедрения нужны измерения памяти, задержки, энергопотребления.');
 items(s,['Multi-head GRU повышает качество SED при сопоставимом размере в части исследованных конфигураций.','Cross Mean Teacher улучшает исходную пару задач при поочерёдной оптимизации.','MTL-LTH сохраняет AR −1,3% на GC, AC и SCR при 30 тыс. активных параметров.'],{y:170,gap:112,h:96,size:28});
 para(s,'Единая сеть решает пять задач, но её AR остаётся отрицательным. Совместное применение подходов не гарантирует суммирования преимуществ.',535,105,30);
}
// 29
{
 const s=slide('Публикации по теме диссертации','dissertation/biblio/othercites.bib: surkov2025memory; сурков2024совместное; surkov2026one','Библиографические сведения воспроизведены из диссертации. Порядок соответствует положениям, а не году. Не добавлены непроверенные утверждения об индексации.');
 items(s,[
 'Surkov M. K. Memory-Efficient Sound Event Detection using Multi-Head Gated Recurrent Unit.\n37th FRUCT, 2025. P. 311–316.',
 'Сурков М. К. Совместное распознавание акустических сцен и аудиособытий с помощью многозадачного обучения компактных моделей.\nНаучно-технический вестник ИТМО. 2024. Т. 24, № 5. С. 758–769.',
 'Surkov M. K. One Model–Three Tasks: Discovering a Shared Winning Ticket for Low-Complexity Audio Intelligence.\nICASSP 2026. P. 15342–15346.'
 ],{y:170,gap:155,h:135,size:25});
}
// 30
{
 const s=slide('Апробация работы',CHAR,'Перечень конференций и даты воспроизведены из раздела об апробации диссертации. Слайды не утверждают наличие доклада на дополнительных мероприятиях.');
 items(s,[
 'ICASSP 2026\n4–8 мая 2026, Барселона, Испания',
 '38-я конференция FRUCT\n5–7 ноября 2025, Хельсинки, онлайн',
 '37-я конференция FRUCT\n14–16 мая 2025, Хельсинки, онлайн',
 'XIV Конгресс молодых учёных\n7–11 апреля 2025',
 '54-я научная и учебно-методическая конференция ИТМО\n27–31 января 2025',
 '53-я научная и учебно-методическая конференция ИТМО\n29 января – 2 февраля 2024'
 ],{y:155,gap:82,h:72,size:24});
}
if(p.slides.items.length!==30)throw new Error('Expected 30 slides');
await fs.writeFile(path.join(WORK,'outline.md'),'# Презентация диссертации\n\n'+outlines.map(x=>`${x.slide}. ${x.title}`).join('\n')+'\n');
await fs.writeFile(path.join(TMP,'outline.json'),JSON.stringify(outlines,null,2));
const candidatePath=path.join(TMP,'candidate.pptx');
await(await PresentationFile.exportPptx(p)).save(candidatePath);
console.log('Draft exported');
for(let i=0;i<p.slides.items.length;i++){
 const b=await p.export({slide:p.slides.items[i],format:'png',scale:1});
 await fs.writeFile(path.join(TMP,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await b.arrayBuffer()));
}
console.log('30 previews exported');
await fs.writeFile(path.join(TMP,'presentation.json'),JSON.stringify(p.toProto()));
const finalPath=path.join(WORK,'output','phd_defense_final.pptx');
const result=await finalizePresentation({workspaceDir:WORK,candidatePath,finalPath,pythonExecutable:path.join(RT,'python/bin/python3'),integrityValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit',...[12,13,15,18,19,24,25,26].flatMap(n=>['--require-native-table-slide',String(n)])],explicitTotalSlideCount:30,requiredNativeTableOwnerSlides:[12,13,15,18,19,24,25,26],requiredNativeChartOwnerSlides:[23],materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:['Arial','DejaVu Sans']},verifyArtifactToolImport:true,receiptPath:path.join(TMP,'validation-goal-restored.json')});
console.log(JSON.stringify(result));

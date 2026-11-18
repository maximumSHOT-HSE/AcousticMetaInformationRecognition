# Локальная работа с диссертацией

Проект извлечён из PHD_v2.zip в эту папку. Главный документ — dissertation.tex. Исходный архив и текст глав сохранены; изменена только необходимая для успешной компиляции преамбула.

## Сборка PDF

Из корня репозитория:

```bash
python3 dissertation/build.py
```

Либо из этой папки:

```bash
python3 build.py
# или
make -f Makefile.local
```

Результат: `build/dissertation/dissertation.pdf`. Служебные файлы, SyncTeX, логи проходов и `warnings.txt` лежат рядом в build/dissertation/. Папка build исключена из Git.

В основной диссертации пока оставлен один временный титульный лист без
напечатанного номера. Он заменяет четыре титульных листа, которые будут
подготовлены позднее. Оглавление начинается с номера 5; далее нумерация
непрерывна до последней страницы, включая полные тексты статей в приложении.
Поэтому до замены титулов номер страницы начиная с оглавления на три больше
её физической позиции в PDF. Приложенные статьи размещаются на А4 с местом
над текстом для сквозного номера диссертации.

Скрипт выполняет XeLaTeX → Biber → повторные XeLaTeX-проходы до стабилизации оглавления/ссылок (не более 7 проходов). При ошибке возвращает ненулевой код и печатает хвост лога. Shell escape не включён. Зависимости Python отсутствуют, virtualenv не нужен. Исходный Makefile из Overleaf требует отсутствующий latexmk; для локальной сборки используйте build.py или Makefile.local.

Проверка установленного ПО и шрифтов:

```bash
python3 build.py --check
```

Автоматическая пересборка при изменении .tex/.bib/изображений:

```bash
python3 build.py --watch
```

Остановить — Ctrl+C. PDF можно открыть в обычном просмотрщике с автообновлением.

## VS Code

Откройте папку dissertation как отдельную workspace. При установленном расширении LaTeX Workshop используйте рецепт `Local XeLaTeX + Biber` (Ctrl+Alt+B). Настройки в .vscode/settings.json. PDF viewer ищет результат в build/dissertation/. Команда из терминала работает без расширений редактора.

## Зависимости

На текущем компьютере уже есть XeTeX (TeX Live 2023/Debian), Biber 2.19, используемые TeX-пакеты и шрифты Times New Roman, Arial, Courier New. Системное ПО не переустанавливалось.

Для другого Ubuntu/Debian-компьютера ориентировочный набор:

```bash
sudo apt-get update
sudo apt-get install texlive-xetex texlive-latex-extra texlive-lang-cyrillic \
  texlive-science texlive-bibtex-extra biber fontconfig poppler-utils
```

Шрифты Times New Roman, Arial и Courier New устанавливаются отдельно из доступного вам лицензированного источника (например, пакет ttf-mscorefonts-installer при доступности в системе и принятии его условий). После установки — `fc-cache -f`, затем `python3 build.py --check`. Скрипт проверяет именно семейства шрифтов, чтобы не собрать незаметно документ с fontconfig fallback.

## Исправления после экспорта Overleaf

- Dissertation/userpackages.tex: отключён floatrow, конфликтующий с float из algorithm; активных команд floatrow в проекте нет. Добавлен ragged2e для существующих вызовов justifying.
- common/packages.tex: языки cleveref заданы явно (english,russian), поскольку polyglossia получает основной язык позже. Это устраняет ошибку при begin{document}.
- common/newnames.tex: propositions связан с существующим defpositions — стиль заголовка продолжает задаваться шаблоном.
- Dissertation/appendixsetup.tex: устаревший sectionformat заменён на существующий titleformat из titlesec.

Текст диссертации, формулы, изображения и библиографические записи не редактировались. Библиография содержит исходные дубли ключей и нестандартные month; Biber пишет подробности в build/dissertation/biber-console.txt и dissertation.blg. Вёрсточные предупреждения исходного текста собраны в warnings.txt. Это не означает редакционную или ГОСТ-проверку содержания.

## Автореферат

`python3 build.py synopsis` — отдельная цель для synopsis.tex с результатом build/synopsis/synopsis.pdf. Результат — `build/synopsis/synopsis.pdf`. Это отдельный реферат с теми же общей характеристикой и содержательным изложением, которые включаются в основную диссертацию. Его титульный лист не содержит неподтверждённых сведений об оппонентах и дате защиты.

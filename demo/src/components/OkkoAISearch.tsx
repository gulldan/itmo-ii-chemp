import { startTransition, useEffect, useRef, useState } from "react";
import * as React from "react";
import { Gift, Search, Sparkles, UserCircle2, X } from "lucide-react";
import okkoLogo from "@/assets/okko-logo.svg";
import okkoHero from "@/assets/okko-hero-center.jpg";
import poster1 from "@/assets/poster-1.jpg";
import poster2 from "@/assets/poster-2.jpg";
import poster3 from "@/assets/poster-3.jpg";
import poster4 from "@/assets/poster-4.jpg";
import poster5 from "@/assets/poster-5.jpg";
import poster6 from "@/assets/poster-6.jpg";
import series1 from "@/assets/series-1.jpg";
import series2 from "@/assets/series-2.jpg";
import series3 from "@/assets/series-3.jpg";
import series4 from "@/assets/series-4.jpg";
import series5 from "@/assets/series-5.jpg";
import sceneTitanic from "@/assets/scene-titanic.jpg";
import sceneUp from "@/assets/scene-up.jpg";
import sceneBladerunner from "@/assets/scene-bladerunner.jpg";
import sceneOppenheimer from "@/assets/scene-oppenheimer.jpg";
import sceneDune from "@/assets/scene-dune.jpg";
import sceneShawshank from "@/assets/scene-shawshank.jpg";
import sceneInterstellar from "@/assets/scene-interstellar.jpg";
import sceneInception from "@/assets/scene-inception.jpg";
import clipTitanic from "@/assets/clip-titanic.mp4";
import clipUp from "@/assets/clip-up.mp4";
import clipBladerunner from "@/assets/clip-bladerunner.mp4";
import clipOppenheimer from "@/assets/clip-oppenheimer.mp4";
import clipDune from "@/assets/clip-dune.mp4";
import clipShawshank from "@/assets/clip-shawshank.mp4";
import clipInterstellar from "@/assets/clip-interstellar.mp4";
import clipInception from "@/assets/clip-inception.mp4";

interface OkkoAISearchProps {
  onClose: () => void;
}

/* ── 5 demo scenarios ── */

const SCENES_0 = [
  {
    movie: "Титаник",
    year: 1997,
    rating: "8.4",
    timestamp: "00:42:18",
    genre: "Драма",
    duration: "3 ч 14 мин",
    age: "12+",
    description:
      "Джек стоит на носу корабля с раскинутыми руками и кричит «Я король мира!» — закат, океан, абсолютная свобода.",
    confidence: 99,
    image: sceneTitanic,
  },
  {
    movie: "Побег из Шоушенка",
    year: 1994,
    rating: "9.1",
    timestamp: "01:55:40",
    genre: "Драма",
    duration: "2 ч 22 мин",
    age: "16+",
    description:
      "Энди стоит под проливным дождём, раскинув руки — первые секунды свободы после 19 лет в тюрьме.",
    confidence: 78,
    image: sceneShawshank,
  },
  {
    movie: "Титаник",
    year: 1997,
    rating: "8.4",
    timestamp: "02:45:10",
    genre: "Драма",
    duration: "3 ч 14 мин",
    age: "12+",
    description:
      "Роза лежит на двери посреди ледяного океана, Джек держится за край — самая обсуждаемая сцена в истории кино.",
    confidence: 67,
    image: sceneTitanic,
  },
  {
    movie: "Начало",
    year: 2010,
    rating: "8.7",
    timestamp: "00:34:20",
    genre: "Фантастика",
    duration: "2 ч 28 мин",
    age: "16+",
    description:
      "Ариадна впервые конструирует сон — город складывается пополам, создавая зеркальный мир.",
    confidence: 52,
    image: sceneInception,
  },
  {
    movie: "Интерстеллар",
    year: 2014,
    rating: "8.8",
    timestamp: "02:40:12",
    genre: "Фантастика",
    duration: "2 ч 49 мин",
    age: "16+",
    description:
      "Купер встречает постаревшую дочь на космической станции — она пожилая, он не изменился.",
    confidence: 41,
    image: sceneInterstellar,
  },
];

const SCENES_1 = [
  {
    movie: "Вверх",
    year: 2009,
    rating: "8.3",
    timestamp: "00:04:20",
    genre: "Мультфильм",
    duration: "1 ч 36 мин",
    age: "0+",
    description:
      "Четырёхминутный монтаж жизни Карла и Элли — от свадьбы до старости. Без слов рассказана целая жизнь, полная любви и потерь.",
    confidence: 97,
    image: sceneUp,
  },
  {
    movie: "Интерстеллар",
    year: 2014,
    rating: "8.8",
    timestamp: "01:42:15",
    genre: "Фантастика",
    duration: "2 ч 49 мин",
    age: "16+",
    description:
      "Купер смотрит видеосообщения от повзрослевших детей — годы прошли за минуты из-за гравитации. Он плачет.",
    confidence: 74,
    image: sceneInterstellar,
  },
  {
    movie: "Побег из Шоушенка",
    year: 1994,
    rating: "9.1",
    timestamp: "01:12:30",
    genre: "Драма",
    duration: "2 ч 22 мин",
    age: "16+",
    description:
      "Старик Брукс выходит на свободу после 50 лет — мир изменился, а он остался прежним. Трагедия одиночества.",
    confidence: 62,
    image: sceneShawshank,
  },
  {
    movie: "Вверх",
    year: 2009,
    rating: "8.3",
    timestamp: "01:18:45",
    genre: "Мультфильм",
    duration: "1 ч 36 мин",
    age: "0+",
    description:
      "Карл открывает книгу приключений Элли и видит фотографии их совместной жизни — «Спасибо за приключение. Начни новое».",
    confidence: 55,
    image: sceneUp,
  },
  {
    movie: "Дюна: Часть вторая",
    year: 2024,
    rating: "8.6",
    timestamp: "02:30:00",
    genre: "Фантастика",
    duration: "2 ч 46 мин",
    age: "16+",
    description:
      "Чани смотрит вдаль на горизонт пустыни — она потеряла Пола, и в её глазах боль и решимость.",
    confidence: 43,
    image: sceneDune,
  },
];

const SCENES_2 = [
  {
    movie: "Бегущий по лезвию 2049",
    year: 2017,
    rating: "8.0",
    timestamp: "01:34:50",
    genre: "Фантастика",
    duration: "2 ч 44 мин",
    age: "18+",
    description:
      "Репликант К стоит один под неоновым дождём на пустой улице Лос-Анджелеса. Монолог о том, что значит быть настоящим.",
    confidence: 74,
    image: sceneBladerunner,
  },
  {
    movie: "Начало",
    year: 2010,
    rating: "8.7",
    timestamp: "02:21:07",
    genre: "Фантастика",
    duration: "2 ч 28 мин",
    age: "16+",
    description:
      "Волчок крутится на столе — Кобб уходит к детям, не дожидаясь результата. Зритель навсегда в неведении.",
    confidence: 61,
    image: sceneInception,
  },
  {
    movie: "Побег из Шоушенка",
    year: 1994,
    rating: "9.1",
    timestamp: "01:55:40",
    genre: "Драма",
    duration: "2 ч 22 мин",
    age: "16+",
    description:
      "Энди стоит под ливнем — но это не грусть, а освобождение. Дождь смывает 19 лет заключения.",
    confidence: 53,
    image: sceneShawshank,
  },
  {
    movie: "Интерстеллар",
    year: 2014,
    rating: "8.8",
    timestamp: "02:31:45",
    genre: "Фантастика",
    duration: "2 ч 49 мин",
    age: "16+",
    description:
      "Купер в тессеракте — пятимерное пространство, где время физически осязаемо. Он пытается докричаться до дочери через книжную полку.",
    confidence: 47,
    image: sceneInterstellar,
  },
  {
    movie: "Оппенгеймер",
    year: 2023,
    rating: "8.5",
    timestamp: "02:38:00",
    genre: "Биография",
    duration: "3 ч 00 мин",
    age: "18+",
    description:
      "Оппенгеймер сидит один в кабинете после слушаний — дождь за окном, тишина, вес содеянного.",
    confidence: 40,
    image: sceneOppenheimer,
  },
];

const SCENES_3 = [
  {
    movie: "Оппенгеймер",
    year: 2023,
    rating: "8.5",
    timestamp: "02:05:30",
    genre: "Биография",
    duration: "3 ч 00 мин",
    age: "18+",
    description:
      "Испытание «Тринити» — первый ядерный взрыв. Оппенгеймер смотрит на гриб и произносит: «Я стал смертью, разрушителем миров».",
    confidence: 97,
    image: sceneOppenheimer,
  },
  {
    movie: "Дюна: Часть вторая",
    year: 2024,
    rating: "8.6",
    timestamp: "02:15:40",
    genre: "Фантастика",
    duration: "2 ч 46 мин",
    age: "16+",
    description:
      "Пол пьёт воду жизни и видит будущее — миллиарды погибших во имя «священной войны». Он в ужасе от собственной судьбы.",
    confidence: 71,
    image: sceneDune,
  },
  {
    movie: "Интерстеллар",
    year: 2014,
    rating: "8.8",
    timestamp: "01:08:30",
    genre: "Фантастика",
    duration: "2 ч 49 мин",
    age: "16+",
    description:
      "Корабль приближается к Гаргантюа — визуализация чёрной дыры, получившая научную награду за точность.",
    confidence: 58,
    image: sceneInterstellar,
  },
  {
    movie: "Бегущий по лезвию 2049",
    year: 2017,
    rating: "8.0",
    timestamp: "02:30:15",
    genre: "Фантастика",
    duration: "2 ч 44 мин",
    age: "18+",
    description:
      "К лежит на ступенях под снегом — он сделал выбор, который стоил ему жизни. Тишина и падающий снег.",
    confidence: 46,
    image: sceneBladerunner,
  },
  {
    movie: "Начало",
    year: 2010,
    rating: "8.7",
    timestamp: "01:12:40",
    genre: "Фантастика",
    duration: "2 ч 28 мин",
    age: "16+",
    description:
      "Артур дерётся в коридоре без гравитации — камера вращается, создавая культовую сцену боя в невесомости.",
    confidence: 42,
    image: sceneInception,
  },
];

const SCENES_4 = [
  {
    movie: "Дюна: Часть вторая",
    year: 2024,
    rating: "8.6",
    timestamp: "01:28:15",
    genre: "Фантастика",
    duration: "2 ч 46 мин",
    age: "16+",
    description:
      "Пол Атрейдес впервые оседлал песчаного червя — эпический кадр с масштабом IMAX, от которого захватывает дух.",
    confidence: 96,
    image: sceneDune,
  },
  {
    movie: "Интерстеллар",
    year: 2014,
    rating: "8.8",
    timestamp: "01:08:30",
    genre: "Фантастика",
    duration: "2 ч 49 мин",
    age: "16+",
    description:
      "Эндюранс летит сквозь кротовую нору — визуальный шедевр, где пространство искривляется вокруг корабля.",
    confidence: 73,
    image: sceneInterstellar,
  },
  {
    movie: "Побег из Шоушенка",
    year: 1994,
    rating: "9.1",
    timestamp: "01:55:40",
    genre: "Драма",
    duration: "2 ч 22 мин",
    age: "16+",
    description:
      "Энди ползёт через канализационную трубу — 500 метров грязи ради свободы. Затем дождь и раскинутые руки.",
    confidence: 59,
    image: sceneShawshank,
  },
  {
    movie: "Оппенгеймер",
    year: 2023,
    rating: "8.5",
    timestamp: "02:05:30",
    genre: "Биография",
    duration: "3 ч 00 мин",
    age: "18+",
    description:
      "Ударная волна от взрыва доходит до наблюдателей — секунды тишины, а потом оглушительный грохот.",
    confidence: 51,
    image: sceneOppenheimer,
  },
  {
    movie: "Титаник",
    year: 1997,
    rating: "8.4",
    timestamp: "02:20:00",
    genre: "Драма",
    duration: "3 ч 14 мин",
    age: "12+",
    description:
      "Корабль разламывается пополам — люди падают в ледяную воду. Масштаб катастрофы, снятый одним кадром.",
    confidence: 44,
    image: sceneTitanic,
  },
];

const CLIP_MAP: Record<string, string> = {
  [sceneTitanic]: clipTitanic,
  [sceneUp]: clipUp,
  [sceneBladerunner]: clipBladerunner,
  [sceneOppenheimer]: clipOppenheimer,
  [sceneDune]: clipDune,
  [sceneShawshank]: clipShawshank,
  [sceneInterstellar]: clipInterstellar,
  [sceneInception]: clipInception,
};

const ALL_SCENES = [SCENES_0, SCENES_1, SCENES_2, SCENES_3, SCENES_4];

type SceneType = (typeof SCENES_0)[0];

type SearchCardItem = {
  title: string;
  image: string;
  badges?: string[];
  meta?: string[];
  match?: number;
  timestamp?: string;
  clip?: string;
  description?: string;
};

type SearchExample = {
  label: string;
  query: string;
  sceneIndex: number;
};

const SEARCH_EXAMPLES = [
  {
    label: "Король мира",
    query: "Парень раскинул руки на корабле и кричит что он король мира",
    sceneIndex: 0,
  },
  {
    label: "Свобода под дождём",
    query: "Человек стоит под дождём с раскинутыми руками и чувствует свободу",
    sceneIndex: 0,
  },
  {
    label: "Карл и Элли",
    query: "Грустный момент в мультике, старик вспоминает жизнь с женой",
    sceneIndex: 1,
  },
  {
    label: "Жизнь без слов",
    query: "Мультфильм где без слов показывают всю жизнь пары от молодости до старости",
    sceneIndex: 1,
  },
  {
    label: "Неоновый дождь",
    query: "Чувак стоит под дождём в каком-то неоновом городе и философствует",
    sceneIndex: 2,
  },
  {
    label: "Кто я такой",
    query: "Одинокий герой в футуристическом городе размышляет что значит быть настоящим",
    sceneIndex: 2,
  },
  {
    label: "Испытание Тринити",
    query: "Взрыв атомной бомбы, учёный в шоке от того что создал",
    sceneIndex: 3,
  },
  {
    label: "Я стал смертью",
    query: "Учёный смотрит на первый ядерный взрыв и понимает что натворил",
    sceneIndex: 3,
  },
  {
    label: "Песчаный червь",
    query: "Гигантский червь в пустыне, парень едет на нём верхом",
    sceneIndex: 4,
  },
  {
    label: "IMAX пески",
    query: "Эпическая сцена в пустыне где герой оседлал огромного червя",
    sceneIndex: 4,
  },
  {
    label: "Чёрная дыра",
    query: "Корабль подлетает к чёрной дыре и всё выглядит космически огромным",
    sceneIndex: 4,
  },
  {
    label: "Волчок на столе",
    query: "Финал фильма где крутится волчок и непонятно сон это или нет",
    sceneIndex: 2,
  },
] satisfies SearchExample[];

const SEARCH_KEYWORDS = [
  ["кораб", "король мира", "джек", "роза", "титаник", "носу"],
  ["мультик", "старик", "женой", "элли", "карл", "вверх", "груст"],
  ["дожд", "неонов", "город", "философ", "репликант", "один", "2049"],
  ["атом", "бомб", "учен", "оппенг", "тринити", "взрыв", "разрушител"],
  ["черв", "пустын", "дюна", "пол", "верхом", "песчан"],
] as const;

const POPULAR_SEARCHES: SearchCardItem[] = [
  { title: "Горничная", image: poster4, badges: ["ПРЕМЬЕРА"] },
  { title: "Встать на ноги", image: series1, badges: ["НОВАЯ СЕРИЯ"] },
  { title: "Секс. До и после", image: series5 },
  { title: "Праздники", image: series2 },
  { title: "Постучись в мою дверь 2", image: poster2, badges: ["НОВАЯ СЕРИЯ"] },
  { title: "На льду", image: okkoHero, badges: ["ПРЕМЬЕРА"] },
];

const POPULAR_OKKO: SearchCardItem[] = [
  { title: "Трофей", image: poster1 },
  { title: "Возвращение в Сайлент Хилл", image: poster3 },
  { title: "Дикий робот", image: poster5 },
  { title: "Последний дом", image: poster6 },
  { title: "Солнце, море, два ствола", image: series4, badges: ["НОВАЯ СЕРИЯ"] },
  { title: "Мотай!", image: series3, badges: ["ПРЕМЬЕРА"] },
];

const pageSectionClassName = "mx-auto max-w-[1400px] px-6 md:px-8";

const pluralize = (count: number, forms: [string, string, string]) => {
  const remainder10 = count % 10;
  const remainder100 = count % 100;

  if (remainder10 === 1 && remainder100 !== 11) {
    return forms[0];
  }

  if (remainder10 >= 2 && remainder10 <= 4 && (remainder100 < 12 || remainder100 > 14)) {
    return forms[1];
  }

  return forms[2];
};

const formatResultsCount = (count: number) =>
  `${count} ${pluralize(count, ["совпадение", "совпадения", "совпадений"])}`;

const getConfidenceTone = (confidence: number) => {
  if (confidence >= 90) {
    return "bg-[#7d65ee] text-white";
  }

  if (confidence >= 70) {
    return "bg-[#7d65ee]/70 text-white";
  }

  return "bg-white/20 text-white";
};

const resolveSceneIndex = (value: string) => {
  const normalized = value.toLowerCase();
  let bestIndex = 0;
  let bestScore = -1;

  SEARCH_KEYWORDS.forEach((keywords, index) => {
    const score = keywords.reduce((acc, keyword) => {
      if (!normalized.includes(keyword)) {
        return acc;
      }

      return acc + (keyword.includes(" ") ? 3 : 1);
    }, 0);

    if (score > bestScore) {
      bestScore = score;
      bestIndex = index;
    }
  });

  return bestScore > 0 ? bestIndex : 0;
};

const dedupeScenes = (scenes: SceneType[]) =>
  scenes.filter(
    (scene, index, array) => index === array.findIndex((item) => item.image === scene.image),
  );

const sceneToCardItem = (scene: SceneType): SearchCardItem => {
  const clip = CLIP_MAP[scene.image];

  return {
    title: scene.movie,
    image: scene.image,
    match: scene.confidence,
    timestamp: scene.timestamp,
    description: scene.description,
    meta: [scene.rating, String(scene.year), scene.genre, scene.age],
    ...(clip ? { clip } : {}),
  };
};

const SearchHeader = ({
  query,
  onClose,
  onQueryChange,
  onSubmit,
  inputRef,
}: {
  query: string;
  onClose: () => void;
  onQueryChange: (value: string) => void;
  onSubmit: (event: React.FormEvent<HTMLFormElement>) => void;
  inputRef: React.RefObject<HTMLTextAreaElement | null>;
}) => (
  <header className="fixed inset-x-0 top-0 z-50 bg-black">
    <form
      onSubmit={onSubmit}
      className="mx-auto flex min-h-[92px] max-w-[1400px] items-center gap-5 px-6 py-4 md:px-8"
    >
      <button type="button" onClick={onClose} className="shrink-0" aria-label="OKKO">
        <img src={okkoLogo} alt="Okko" className="h-[34px] w-auto brightness-0 invert" />
      </button>

      <div className="min-w-0 flex-1">
        <div className="flex items-start gap-4 border-b border-white/10 pb-3">
          <Search className="mt-1 h-8 w-8 shrink-0 text-white" />
          <textarea
            ref={inputRef}
            value={query}
            onChange={(event) => onQueryChange(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                event.currentTarget.form?.requestSubmit();
              }
            }}
            onInput={(event) => {
              const el = event.currentTarget;
              el.style.height = "auto";
              el.style.height = `${el.scrollHeight}px`;
            }}
            rows={1}
            placeholder="Опишите сцену, момент или сюжет — AI найдёт нужный фильм"
            className="w-full resize-none overflow-hidden bg-transparent text-[16px] font-medium leading-snug text-white outline-none placeholder:text-white/40 sm:text-[18px] md:text-[22px]"
          />
        </div>
      </div>

      <button
        type="button"
        onClick={onClose}
        aria-label="Закрыть поиск"
        className="inline-flex h-11 w-11 items-center justify-center rounded-full text-white/72 transition-colors hover:bg-white/[0.04] hover:text-white"
      >
        <X className="h-7 w-7" />
      </button>

      <button className="hidden items-center gap-3 text-[18px] font-semibold text-white/70 transition-colors hover:text-white md:inline-flex">
        <Gift className="h-6 w-6" />
        Ввести промокод
      </button>

      <button className="inline-flex items-center gap-3 text-[18px] font-semibold text-white/70 transition-colors hover:text-white">
        <UserCircle2 className="h-6 w-6" />
        <span className="hidden sm:inline">Войти</span>
      </button>
    </form>
  </header>
);

const SearchRow = ({
  title,
  items,
  showResults = true,
}: {
  title: string;
  items: SearchCardItem[];
  showResults?: boolean;
}) => (
  <section className="mt-8">
    <h2 className="mb-4 text-[24px] font-semibold tracking-[-0.05em] text-white md:text-[30px]">
      {title}
    </h2>
    <div className="flex gap-2.5 overflow-x-auto overflow-y-visible py-2 pr-6 no-scrollbar overscroll-x-contain [-webkit-overflow-scrolling:touch] [transform:translateZ(0)]">
      {items.map((item, index) => (
        <SearchCard
          key={`${title}-${item.title}-${item.image}`}
          item={item}
          index={index}
          showResults={showResults}
        />
      ))}
    </div>
  </section>
);

const SearchCard = ({
  item,
  index,
  showResults,
}: {
  item: SearchCardItem;
  index: number;
  showResults: boolean;
}) => {
  const [hovered, setHovered] = useState(false);
  const [previewVisible, setPreviewVisible] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);
  const hoverTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (hoverTimerRef.current) {
        clearTimeout(hoverTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    const node = videoRef.current;
    if (!node || !item.clip || !previewVisible) {
      return;
    }

    node.currentTime = 0;
    node.play().catch(() => {});

    return () => {
      node.pause();
      node.currentTime = 0;
    };
  }, [previewVisible, item.clip]);

  const handlePointerEnter = () => {
    setHovered(true);

    if (!item.clip) {
      return;
    }

    if (hoverTimerRef.current) {
      clearTimeout(hoverTimerRef.current);
    }

    hoverTimerRef.current = window.setTimeout(() => {
      setPreviewVisible(true);
    }, 80);
  };

  const handlePointerLeave = () => {
    setHovered(false);
    setPreviewVisible(false);

    if (hoverTimerRef.current) {
      clearTimeout(hoverTimerRef.current);
      hoverTimerRef.current = null;
    }
  };

  return (
    <article
      className={`w-[272px] shrink-0 transform-gpu overflow-hidden rounded-[10px] ring-1 ring-inset ring-white/8 bg-[#111114] transition-[transform,box-shadow,ring-color,opacity] duration-200 ease-out [contain:layout_paint] will-change-transform md:w-[296px] lg:w-[320px] ${
        showResults ? "translate-y-0 opacity-100" : "translate-y-3 opacity-0"
      } ${hovered ? "z-10 -translate-y-2 scale-[1.05] ring-white/16 shadow-[0_0_20px_rgba(0,0,0,0.7)]" : ""}`}
      style={{ transitionDelay: `${index * 50}ms` }}
      onPointerEnter={handlePointerEnter}
      onPointerLeave={handlePointerLeave}
    >
      <div className="relative aspect-[16/9] overflow-hidden">
        <img
          src={item.image}
          alt={item.title}
          loading="lazy"
          decoding="async"
          className={`h-full w-full object-cover transition-[transform,opacity] duration-300 ${
            previewVisible && item.clip ? "scale-[1.025] opacity-0" : "scale-100 opacity-100"
          }`}
        />
        {item.clip && previewVisible ? (
          <video
            ref={videoRef}
            src={item.clip}
            poster={item.image}
            muted
            loop
            playsInline
            preload="none"
            className={`absolute inset-0 h-full w-full object-cover transition-[transform,opacity] duration-300 ${
              previewVisible ? "scale-[1.025] opacity-100" : "scale-100 opacity-0"
            }`}
          />
        ) : null}
        <div className="absolute inset-0 bg-gradient-to-t from-black/80 via-black/20 to-transparent" />

        <div className="absolute left-3 top-3 flex flex-wrap gap-2">
          {item.match != null ? (
            <span
              className={`rounded-md px-2.5 py-1 text-[11px] font-bold ${getConfidenceTone(item.match)}`}
            >
              {item.match}%
            </span>
          ) : (
            item.badges?.map((badge) => (
              <span
                key={`${item.title}-${badge}`}
                className="rounded-md bg-[#7d65ee] px-2.5 py-1 text-[11px] font-bold uppercase text-white"
              >
                {badge}
              </span>
            ))
          )}
        </div>

        {item.timestamp ? (
          <div className="absolute right-3 top-3 rounded-md border border-white/12 bg-black/50 px-2.5 py-1 text-[11px] font-medium text-white/76">
            {item.timestamp}
          </div>
        ) : null}

        <div className="absolute inset-x-0 bottom-0 p-3.5">
          <div className="text-[17px] font-semibold leading-tight tracking-[-0.03em] text-white">
            {item.title}
          </div>
          {item.meta ? (
            <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[11px] text-white/64">
              {item.meta.map((entry) =>
                /^\d\.\d$/.test(entry) ? (
                  <span
                    key={`${item.title}-${entry}`}
                    className="rounded-[4px] bg-[#16a34a] px-1.5 py-0.5 text-[10px] font-bold text-white"
                  >
                    {entry}
                  </span>
                ) : (
                  <span key={`${item.title}-${entry}`}>{entry}</span>
                ),
              )}
            </div>
          ) : null}
          {item.description ? (
            <p
              className={`mt-2 line-clamp-2 text-[12px] leading-[1.4] text-white/50 transition-opacity duration-200 ${hovered ? "opacity-100" : "opacity-0"}`}
            >
              {item.description}
            </p>
          ) : null}
        </div>
      </div>
    </article>
  );
};

const SearchSkeletonRow = ({ title }: { title: string }) => (
  <section className="mt-8">
    <h2 className="mb-4 text-[24px] font-semibold tracking-[-0.05em] text-white md:text-[30px]">
      {title}
    </h2>
    <div className="flex gap-2.5 overflow-x-auto pb-2 pr-6 no-scrollbar overscroll-x-contain">
      {[0, 1, 2, 3].map((item) => (
        <div
          key={`${title}-${item}`}
          className="w-[272px] shrink-0 overflow-hidden rounded-[10px] ring-1 ring-inset ring-white/8 bg-[#111114] md:w-[296px] lg:w-[320px]"
        >
          <div className="aspect-[16/9] animate-pulse bg-white/[0.04]" />
        </div>
      ))}
    </div>
  </section>
);

const ExampleRail = ({
  examples,
  activeExampleIndex,
  onExampleSelect,
}: {
  examples: SearchExample[];
  activeExampleIndex: number | null;
  onExampleSelect: (index: number) => void;
}) => (
  <section className="pt-6">
    <div className="mb-3 text-[14px] font-medium text-white/42">Примеры запросов</div>
    <div className="flex gap-2 overflow-x-auto pb-2 pr-6 no-scrollbar overscroll-x-contain">
      {examples.map((example, index) => (
        <button
          key={example.query}
          type="button"
          onClick={() => onExampleSelect(index)}
          className={`shrink-0 rounded-full border px-4 py-2 text-[14px] font-medium transition-colors ${
            activeExampleIndex === index
              ? "border-white/16 bg-white/[0.08] text-white"
              : "border-white/8 bg-white/[0.02] text-white/60 hover:border-white/14 hover:text-white"
          }`}
        >
          {example.label}
        </button>
      ))}
    </div>
  </section>
);

const SearchResultMeta = ({
  searching,
  matchesCount,
}: {
  searching: boolean;
  matchesCount: number;
}) => (
  <div className="mb-0 flex flex-wrap items-center gap-3">
    <div
      className={`inline-flex items-center gap-2 rounded-full px-4 py-2 text-[13px] font-semibold ${
        searching
          ? "border border-white/10 bg-white/[0.03] text-white/72"
          : "border border-[#7d65ee]/20 bg-[#7d65ee]/10 text-[#7d65ee]"
      }`}
    >
      <Sparkles className="h-3.5 w-3.5" />
      {searching ? (
        <span>
          Анализируем сцены<span className="anim-blink">|</span>
        </span>
      ) : (
        formatResultsCount(matchesCount)
      )}
    </div>
    {!searching && <div className="text-[14px] text-white/42">AI-поиск по описанию сцены</div>}
  </div>
);

const OkkoAISearch = ({ onClose }: OkkoAISearchProps) => {
  const [query, setQuery] = useState("");
  const [phase, setPhase] = useState<"idle" | "typing" | "ready" | "searching" | "results">("idle");
  const [queryIndex, setQueryIndex] = useState(0);
  const [showResults, setShowResults] = useState(false);
  const [activeExampleIndex, setActiveExampleIndex] = useState<number | null>(0);
  const timerRefs = useRef<number[]>([]);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    return () => timerRefs.current.forEach(clearTimeout);
  }, []);

  useEffect(() => {
    const el = inputRef.current;
    if (el) {
      el.style.height = "auto";
      el.style.height = `${el.scrollHeight}px`;
    }
  }, [query]);

  const clearTimers = React.useCallback(() => {
    timerRefs.current.forEach(clearTimeout);
    timerRefs.current = [];
  }, []);

  const addTimer = React.useCallback((fn: () => void, ms: number) => {
    const id = window.setTimeout(fn, ms);
    timerRefs.current.push(id);
    return id;
  }, []);

  const DEMO_SEQUENCE = React.useMemo(() => [0, 2, 4, 6, 8, 10, 11], []);

  const autoplayRef = useRef(true);
  const demoStepRef = useRef(0);

  const runDemo = React.useCallback(
    (index: number, autoAdvance = false) => {
      const example = SEARCH_EXAMPLES[index];
      if (!example) {
        return;
      }

      clearTimers();
      setShowResults(false);
      setPhase("typing");
      setQueryIndex(example.sceneIndex);
      setActiveExampleIndex(index);
      setQuery("");

      let charIndex = 0;
      const typeNext = () => {
        if (charIndex < example.query.length) {
          setQuery(example.query.slice(0, charIndex + 1));
          charIndex += 1;
          addTimer(typeNext, 18 + Math.random() * 12);
          return;
        }

        addTimer(() => setPhase("searching"), 240);
        addTimer(() => {
          startTransition(() => {
            setPhase("results");
            setShowResults(true);
          });

          if (autoAdvance && autoplayRef.current) {
            addTimer(() => {
              if (!autoplayRef.current) {
                return;
              }
              demoStepRef.current = (demoStepRef.current + 1) % DEMO_SEQUENCE.length;
              runDemo(DEMO_SEQUENCE[demoStepRef.current]!, true);
            }, 5000);
          }
        }, 980);
      };

      addTimer(typeNext, 180);
    },
    [addTimer, clearTimers, DEMO_SEQUENCE],
  );

  const runSearch = React.useCallback(
    (rawQuery?: string) => {
      const nextQuery = (rawQuery ?? query).trim();
      if (!nextQuery) {
        return;
      }

      clearTimers();
      const matchedExampleIndex = SEARCH_EXAMPLES.findIndex(
        (example) => example.query === nextQuery,
      );
      setQuery(nextQuery);
      setQueryIndex(resolveSceneIndex(nextQuery));
      setActiveExampleIndex(matchedExampleIndex >= 0 ? matchedExampleIndex : null);
      setShowResults(false);
      setPhase("searching");

      addTimer(() => {
        startTransition(() => {
          setPhase("results");
          setShowResults(true);
        });
      }, 900);
    },
    [addTimer, clearTimers, query],
  );

  useEffect(() => {
    const id = window.setTimeout(() => {
      inputRef.current?.focus();
      demoStepRef.current = 0;
      autoplayRef.current = true;
      runDemo(DEMO_SEQUENCE[0]!, true);
    }, 700);
    return () => clearTimeout(id);
  }, [runDemo, DEMO_SEQUENCE]);

  const handleSubmit = React.useCallback(
    (event: React.FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      autoplayRef.current = false;
      runSearch();
    },
    [runSearch],
  );

  const handleQueryChange = React.useCallback(
    (value: string) => {
      autoplayRef.current = false;
      clearTimers();
      setQuery(value);
      setActiveExampleIndex(null);
      setPhase(value.trim() ? "ready" : "idle");
      setShowResults(false);
    },
    [clearTimers],
  );

  const matchedScenes = dedupeScenes(ALL_SCENES[queryIndex] ?? ALL_SCENES[0] ?? []);
  const matchedCards = matchedScenes.map(sceneToCardItem);

  const usedImages = new Set(matchedScenes.map((s) => s.image));

  const RELATED_META: string[][] = [
    ["7.6", "2025", "Триллер", "18+"],
    ["8.1", "2026", "Драма", "18+"],
    ["7.8", "2025", "Драма", "18+"],
    ["7.7", "2025", "Комедия", "16+"],
    ["7.4", "2024", "Мелодрама", "16+"],
    ["7.9", "2026", "Драма", "18+"],
    ["8.0", "2025", "Триллер", "16+"],
    ["7.2", "2024", "Ужасы", "18+"],
    ["8.2", "2024", "Мультфильм", "6+"],
    ["7.5", "2025", "Драма", "16+"],
    ["7.9", "2025", "Комедия", "18+"],
    ["8.4", "2026", "Комедия", "18+"],
  ];

  const relatedPool = [...POPULAR_SEARCHES, ...POPULAR_OKKO].filter(
    (item) => !usedImages.has(item.image),
  );

  const relatedCards: SearchCardItem[] = relatedPool.map((item, i) => ({
    title: item.title,
    image: item.image,
    match: Math.max(12, 38 - i * 3 + ((i * 5) % 7)),
    meta: RELATED_META[i % RELATED_META.length] ?? RELATED_META[0]!,
  }));

  const relatedImages = new Set(relatedPool.map((item) => item.image));

  const otherScenes = dedupeScenes(
    ALL_SCENES.flat().filter(
      (scene) => !usedImages.has(scene.image) && !relatedImages.has(scene.image),
    ),
  );

  const extraCards: SearchCardItem[] = otherScenes.map((scene, i) => {
    const card = sceneToCardItem(scene);
    card.match = Math.max(5, 28 - i * 5 + ((i * 3) % 6));
    return card;
  });

  return (
    <div className="min-h-screen bg-black text-white">
      <SearchHeader
        query={query}
        onClose={() => {
          clearTimers();
          onClose();
        }}
        onQueryChange={handleQueryChange}
        onSubmit={handleSubmit}
        inputRef={inputRef}
      />

      <main className="pb-16 pt-[108px]">
        {phase === "results" || phase === "searching" ? (
          <section className={`${pageSectionClassName} pt-4`}>
            <SearchResultMeta
              searching={phase === "searching"}
              matchesCount={matchedCards.length}
            />

            {phase === "searching" ? (
              <>
                <SearchSkeletonRow title="Сцены" />
                <SearchSkeletonRow title="Похожее" />
                <SearchSkeletonRow title="Ещё результаты" />
              </>
            ) : (
              <>
                <SearchRow title="Сцены" items={matchedCards} />
                <SearchRow title="Похожее" items={relatedCards} showResults={showResults} />
                <SearchRow title="Ещё результаты" items={extraCards} showResults={showResults} />
              </>
            )}
          </section>
        ) : (
          <section className={`${pageSectionClassName} pt-8`}>
            <ExampleRail
              examples={SEARCH_EXAMPLES}
              activeExampleIndex={activeExampleIndex}
              onExampleSelect={(i: number) => {
                autoplayRef.current = false;
                runDemo(i);
              }}
            />
            <SearchRow title="Часто ищут" items={POPULAR_SEARCHES} />
            <SearchRow title="Популярное в Okko" items={POPULAR_OKKO} />
          </section>
        )}
      </main>
    </div>
  );
};

export default OkkoAISearch;

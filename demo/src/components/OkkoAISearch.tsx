import { startTransition, useEffect, useRef, useState } from "react";
import * as React from "react";
import { ArrowRight, Bookmark, Clapperboard, Film, Search, Sparkles, VolumeX } from "lucide-react";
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

/* ── 5 diverse demo scenarios ── */

// 1. Universally known — Титаник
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

// 2. Animated — Вверх (мультик)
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

// 3. Complex/vague query — неточная формулировка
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

// 4. Hyped/trending — Оппенгеймер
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

// 5. Epic — Дюна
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

/* ── Clip mapping by image ── */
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

/* ── Scene Card — compact thumbnail, Okko-style hover popup ── */
type SceneType = (typeof SCENES_0)[0];

const SceneCard = ({
  scene,
  index,
  showResults,
}: {
  scene: SceneType;
  index: number;
  showResults: boolean;
}) => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const hoverPlayTimerRef = useRef<number | null>(null);
  const [hovering, setHovering] = useState(false);
  const clip = CLIP_MAP[scene.image];

  const handleMouseEnter = () => {
    setHovering(true);
    if (hoverPlayTimerRef.current) {
      clearTimeout(hoverPlayTimerRef.current);
    }

    if (videoRef.current) {
      hoverPlayTimerRef.current = window.setTimeout(() => {
        videoRef.current?.play().catch(() => {});
      }, 120);
    }
  };

  const handleMouseLeave = () => {
    setHovering(false);
    if (hoverPlayTimerRef.current) {
      clearTimeout(hoverPlayTimerRef.current);
      hoverPlayTimerRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.currentTime = 0;
    }
  };

  useEffect(() => {
    return () => {
      if (hoverPlayTimerRef.current) {
        clearTimeout(hoverPlayTimerRef.current);
      }
    };
  }, []);

  const confidenceColor =
    scene.confidence >= 90
      ? "bg-emerald-500"
      : scene.confidence >= 70
        ? "bg-primary"
        : "bg-amber-500";

  return (
    <div
      className={`relative transition-all duration-300 ${
        showResults ? "opacity-100 translate-y-0" : "opacity-0 translate-y-4"
      } ${hovering ? "z-[120]" : "z-[1]"}`}
      style={{ transitionDelay: `${index * 80 + 80}ms` }}
    >
      <div className="relative" onMouseEnter={handleMouseEnter} onMouseLeave={handleMouseLeave}>
        {/* Base thumbnail card */}
        <div className="relative aspect-[16/9] rounded-[10px] overflow-hidden cursor-pointer group">
          <img
            src={scene.image}
            alt={scene.movie}
            className="w-full h-full object-cover group-hover:scale-[1.02] transition-transform duration-300"
            loading="lazy"
          />
          <div className="absolute inset-0 bg-gradient-to-t from-black/60 via-transparent to-transparent" />

          <div className="absolute top-[8px] left-[8px]">
            <span
              className={`px-[8px] py-[3px] rounded-[4px] text-[10px] font-bold text-foreground uppercase ${confidenceColor}`}
            >
              {scene.confidence}%
            </span>
          </div>

          <div className="absolute bottom-[10px] left-[10px] right-[10px]">
            <span className="text-[13px] font-semibold text-foreground leading-tight drop-shadow-lg">
              {scene.movie}
            </span>
          </div>
        </div>

        {/* Hover popup: always mounted for smoother transitions */}
        <div
          className={`absolute left-1/2 -translate-x-1/2 top-[-18px] w-[calc(100%+44px)] min-w-[320px] rounded-xl overflow-hidden origin-top transition-all duration-200 ${
            hovering
              ? "opacity-100 scale-100 pointer-events-auto"
              : "opacity-0 scale-[0.97] pointer-events-none"
          }`}
          style={{
            background: "#1a1a1a",
            boxShadow: "0 14px 48px rgba(0,0,0,0.72), 0 0 0 1px rgba(255,255,255,0.08)",
          }}
        >
          <div className="relative aspect-video">
            <img
              src={scene.image}
              alt={scene.movie}
              className={`w-full h-full object-cover transition-opacity duration-200 ${hovering && clip ? "opacity-0" : "opacity-100"}`}
              loading="lazy"
            />
            {clip && (
              <video
                ref={videoRef}
                src={clip}
                muted
                loop
                playsInline
                preload="metadata"
                className={`absolute inset-0 w-full h-full object-cover transition-opacity duration-200 ${hovering ? "opacity-100" : "opacity-0"}`}
              />
            )}
            <div className="absolute inset-0 bg-gradient-to-t from-black/65 via-transparent to-transparent" />

            <div className="absolute top-2 left-2 flex items-center gap-1.5 px-2 py-0.5 rounded-md bg-black/60 backdrop-blur-sm">
              <div className="w-1.5 h-1.5 rounded-full bg-red-500 animate-pulse" />
              <span className="text-[10px] font-medium text-foreground">Превью сцены</span>
            </div>

            <div className="absolute top-2 right-2">
              <span
                className={`px-2 py-0.5 rounded text-[11px] font-bold text-foreground ${confidenceColor}`}
              >
                {scene.confidence}%
              </span>
            </div>

            <button className="absolute bottom-2 right-2 w-8 h-8 rounded-full bg-black/60 backdrop-blur-sm flex items-center justify-center">
              <VolumeX className="w-3.5 h-3.5 text-foreground" />
            </button>
          </div>

          <div className="px-4 pt-3 pb-4">
            <h3 className="text-[16px] font-bold text-foreground leading-tight mb-1">
              {scene.movie}
            </h3>
            <p className="text-[12px] text-foreground/60 leading-snug mb-3 line-clamp-2">
              {scene.description}
            </p>

            <div className="flex items-center gap-2 mb-3">
              <span className="inline-flex items-center justify-center min-w-[30px] h-[22px] rounded bg-emerald-600 text-[11px] font-bold text-foreground px-1.5">
                {scene.rating}
              </span>
              <span className="text-[13px] text-muted-foreground">{scene.year}</span>
              <span className="text-[13px] text-muted-foreground">{scene.genre}</span>
              <span className="px-1.5 py-0.5 rounded text-[11px] font-medium text-muted-foreground border border-border">
                {scene.age}
              </span>
            </div>

            <div className="flex items-center gap-2">
              <button className="flex items-center gap-1.5 px-5 py-2.5 rounded-xl bg-primary text-primary-foreground text-[14px] font-semibold hover:bg-primary/90 transition-colors">
                Подробнее
              </button>
              <button className="w-10 h-10 rounded-full bg-secondary/80 flex items-center justify-center hover:bg-secondary transition-colors">
                <Bookmark className="w-4 h-4 text-foreground" />
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

const SEARCH_EXAMPLES = [
  {
    title: "Король мира",
    eyebrow: "Культовая реплика",
    query: "Парень раскинул руки на корабле и кричит что он король мира",
    description: "Если помните только эмоцию и один образ, AI Поиск всё равно найдёт момент.",
  },
  {
    title: "Самый грустный момент",
    eyebrow: "По памяти",
    query: "Грустный момент в мультике, старик вспоминает жизнь с женой",
    description: "Запрос можно сформулировать разговорно, без названия фильма и точных слов.",
  },
  {
    title: "Неоновый дождь",
    eyebrow: "По атмосфере",
    query: "Чувак стоит под дождём в каком-то неоновом городе и философствует",
    description: "Можно искать настроение, визуальный мотив или даже смутное ощущение от сцены.",
  },
  {
    title: "Испытание Тринити",
    eyebrow: "По событию",
    query: "Взрыв атомной бомбы, учёный в шоке от того что создал",
    description: "Работает и для громких сцен, где в памяти осталось только событие и контекст.",
  },
  {
    title: "Песчаный червь",
    eyebrow: "По зрелищу",
    query: "Гигантский червь в пустыне, парень едет на нём верхом",
    description: "Запрос по одному яркому кадру быстро возвращает сцену с таймкодом.",
  },
] as const;

const HERO_POSTERS = [
  {
    image: sceneOppenheimer,
    movie: "Оппенгеймер",
    label: "Тринити",
    timestamp: "02:05:30",
    className: "left-[2%] top-[14%] h-[300px] w-[190px] rotate-[-8deg] md:h-[350px] md:w-[220px]",
    glow: "rgba(123, 47, 191, 0.38)",
  },
  {
    image: sceneBladerunner,
    movie: "Бегущий по лезвию 2049",
    label: "Неоновый дождь",
    timestamp: "01:34:50",
    className:
      "left-[28%] top-[4%] z-20 h-[340px] w-[214px] rotate-[-2deg] md:h-[408px] md:w-[258px]",
    glow: "rgba(34, 197, 94, 0.25)",
  },
  {
    image: sceneDune,
    movie: "Дюна: Часть вторая",
    label: "Песчаный червь",
    timestamp: "01:28:15",
    className: "right-[0%] top-[12%] h-[310px] w-[194px] rotate-[8deg] md:h-[364px] md:w-[228px]",
    glow: "rgba(249, 115, 22, 0.3)",
  },
] as const;

const SEARCH_KEYWORDS = [
  ["кораб", "король мира", "джек", "роза", "титаник", "носу"],
  ["мультик", "старик", "женой", "элли", "карл", "вверх", "груст"],
  ["дожд", "неонов", "город", "философ", "репликант", "один", "2049"],
  ["атом", "бомб", "учен", "оппенг", "тринити", "взрыв", "разрушител"],
  ["черв", "пустын", "дюна", "пол", "верхом", "песчан"],
] as const;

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

const HeroMomentCard = ({
  image,
  movie,
  label,
  timestamp,
  className,
  glow,
}: {
  image: string;
  movie: string;
  label: string;
  timestamp: string;
  className: string;
  glow: string;
}) => (
  <div
    className={`absolute overflow-hidden rounded-[28px] border border-white/10 bg-[#111111] shadow-[0_30px_90px_rgba(0,0,0,0.45)] ${className}`}
    style={{ boxShadow: `0 30px 90px rgba(0,0,0,0.5), 0 0 80px ${glow}` }}
  >
    <img src={image} alt={movie} className="h-full w-full object-cover" draggable={false} />
    <div className="absolute inset-0 bg-gradient-to-t from-black via-black/10 to-transparent" />
    <div className="absolute left-4 top-4 rounded-full border border-white/15 bg-black/45 px-3 py-1 text-[10px] font-semibold uppercase tracking-[0.18em] text-white/85 backdrop-blur-md">
      {label}
    </div>
    <div className="absolute inset-x-0 bottom-0 p-4">
      <div className="rounded-[20px] border border-white/10 bg-black/45 p-4 backdrop-blur-md">
        <div className="mb-1 text-[16px] font-semibold text-white">{movie}</div>
        <div className="flex items-center justify-between text-[12px] text-white/65">
          <span>Найденный момент</span>
          <span>{timestamp}</span>
        </div>
      </div>
    </div>
  </div>
);

const OkkoAISearch = () => {
  const [query, setQuery] = useState("");
  const [phase, setPhase] = useState<"idle" | "typing" | "ready" | "searching" | "results">("idle");
  const [queryIndex, setQueryIndex] = useState<number>(0);
  const [activeExample, setActiveExample] = useState(0);
  const [showResults, setShowResults] = useState(false);
  const timerRefs = useRef<number[]>([]);
  const composerRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    return () => timerRefs.current.forEach(clearTimeout);
  }, []);

  const clearTimers = React.useCallback(() => {
    timerRefs.current.forEach(clearTimeout);
    timerRefs.current = [];
  }, []);

  const addTimer = React.useCallback((fn: () => void, ms: number) => {
    const id = window.setTimeout(fn, ms);
    timerRefs.current.push(id);
    return id;
  }, []);

  const focusComposer = React.useCallback(
    (delay = 0) => {
      addTimer(() => {
        composerRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
        addTimer(() => inputRef.current?.focus(), 220);
      }, delay);
    },
    [addTimer],
  );

  const runDemo = React.useCallback(
    (idx: number) => {
      const example = SEARCH_EXAMPLES[idx];
      if (!example) {
        return;
      }

      clearTimers();
      setActiveExample(idx);
      setQueryIndex(idx);
      setShowResults(false);
      setPhase("typing");
      setQuery("");

      let charIndex = 0;
      const typeNext = () => {
        if (charIndex < example.query.length) {
          setQuery(example.query.slice(0, charIndex + 1));
          charIndex += 1;
          addTimer(typeNext, 24 + Math.random() * 18);
          return;
        }

        addTimer(() => setPhase("searching"), 320);
        addTimer(() => {
          startTransition(() => {
            setPhase("results");
            setShowResults(true);
          });
        }, 1320);
      };

      addTimer(typeNext, 260);
    },
    [addTimer, clearTimers],
  );

  const runSearch = React.useCallback(
    (rawQuery?: string) => {
      const nextQuery = (rawQuery ?? query).trim();
      if (!nextQuery) {
        return;
      }

      clearTimers();
      setQuery(nextQuery);
      setQueryIndex(resolveSceneIndex(nextQuery));
      setActiveExample(resolveSceneIndex(nextQuery));
      setPhase("searching");
      setShowResults(false);

      const nextIndex = resolveSceneIndex(nextQuery);

      addTimer(() => {
        startTransition(() => {
          setQueryIndex(nextIndex);
          setPhase("results");
          setShowResults(true);
        });
      }, 1100);
    },
    [addTimer, clearTimers, query],
  );

  const runDemoCycle = React.useCallback(
    (idx: number) => {
      runDemo(idx);
      addTimer(() => {
        runDemoCycle((idx + 1) % SEARCH_EXAMPLES.length);
      }, 9000);
    },
    [addTimer, runDemo],
  );

  useEffect(() => {
    const id = addTimer(() => runDemoCycle(0), 1200);
    return () => clearTimeout(id);
  }, [addTimer, runDemoCycle]);

  const handleExampleClick = React.useCallback(
    (idx: number) => {
      runDemo(idx);
      focusComposer(120);
    },
    [focusComposer, runDemo],
  );

  const handleSubmit = React.useCallback(
    (event: React.FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      runSearch();
    },
    [runSearch],
  );

  const currentScenes = ALL_SCENES[queryIndex] ?? ALL_SCENES[0] ?? [];
  const previewScenes = currentScenes.slice(0, 3);
  const statusLabel =
    phase === "typing"
      ? "Печатаем запрос"
      : phase === "searching"
        ? "Ищем совпадения"
        : phase === "results"
          ? "Лучшие совпадения"
          : phase === "ready"
            ? "Ваш запрос"
            : "Нажмите на пример";

  return (
    <div className="relative min-h-screen overflow-hidden bg-[#050505] pt-[60px]">
      <div className="pointer-events-none absolute inset-0">
        <div className="absolute left-[-10%] top-[88px] h-[420px] w-[420px] rounded-full bg-[#7b2fbf]/18 blur-[120px]" />
        <div className="absolute right-[-6%] top-[120px] h-[360px] w-[360px] rounded-full bg-emerald-400/12 blur-[110px]" />
        <div className="absolute left-[42%] top-[140px] h-[260px] w-[260px] rounded-full bg-orange-500/12 blur-[90px]" />
        <div className="absolute inset-x-0 top-[260px] h-[420px] bg-gradient-to-b from-transparent via-black/30 to-[#050505]" />
      </div>

      <div className="px-6 pb-6 pt-8 md:px-14">
        <section className="relative mx-auto max-w-[1400px] overflow-hidden rounded-[34px] border border-white/8 bg-[#060606] px-6 py-7 shadow-[0_32px_120px_rgba(0,0,0,0.45)] md:px-10 md:py-10">
          <div className="absolute inset-0 bg-[radial-gradient(circle_at_22%_26%,rgba(123,47,191,0.28),transparent_26%),radial-gradient(circle_at_78%_24%,rgba(34,197,94,0.16),transparent_20%),radial-gradient(circle_at_60%_65%,rgba(249,115,22,0.18),transparent_22%)]" />
          <div className="absolute inset-0 bg-[linear-gradient(120deg,rgba(255,255,255,0.03),transparent_28%,transparent_72%,rgba(255,255,255,0.02))]" />

          <div className="relative grid items-center gap-10 lg:grid-cols-[minmax(0,0.76fr)_minmax(0,1.24fr)]">
            <div className="max-w-[520px]">
              <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/[0.03] px-3 py-2 backdrop-blur-xl">
                <Sparkles className="h-4 w-4 text-primary" />
                <span className="text-[12px] font-semibold uppercase tracking-[0.2em] text-white/72">
                  AI Поиск Okko
                </span>
              </div>

              <h1 className="max-w-[10ch] text-[42px] font-semibold leading-[0.95] text-white md:text-[64px]">
                Вспомнили момент?
                <span className="block bg-gradient-to-r from-white via-white to-white/45 bg-clip-text text-transparent">
                  AI найдёт его.
                </span>
              </h1>

              <p className="mt-4 max-w-[430px] text-[16px] leading-[1.55] text-white/62 md:text-[18px]">
                Печатаем запрос, показываем лучшие совпадения и проценты релевантности.
              </p>

              <div className="mt-6 flex flex-wrap gap-2">
                {SEARCH_EXAMPLES.map((example, index) => (
                  <button
                    key={example.title}
                    onClick={() => handleExampleClick(index)}
                    className={`rounded-full border px-4 py-2 text-[13px] font-medium transition-all duration-200 ${
                      activeExample === index && (phase === "typing" || phase === "results")
                        ? "border-primary/40 bg-primary/14 text-white"
                        : "border-white/10 bg-white/[0.04] text-white/70 hover:border-white/16 hover:bg-white/[0.06] hover:text-white"
                    }`}
                  >
                    {example.title}
                  </button>
                ))}
              </div>

              <button
                onClick={() => {
                  clearTimers();
                  focusComposer(0);
                }}
                className="mt-6 inline-flex h-[52px] items-center justify-center gap-2 rounded-[18px] bg-primary px-6 text-[15px] font-semibold text-white transition-transform duration-200 hover:scale-[1.01] hover:bg-primary/90"
              >
                Попробовать самому
                <ArrowRight className="h-4 w-4" />
              </button>
            </div>

            <div className="relative hidden min-h-[470px] lg:block">
              <div className="absolute inset-0 rounded-[34px] bg-[radial-gradient(circle_at_48%_40%,rgba(123,47,191,0.35),transparent_32%),radial-gradient(circle_at_25%_62%,rgba(34,197,94,0.18),transparent_26%),radial-gradient(circle_at_78%_68%,rgba(249,115,22,0.22),transparent_24%)]" />
              <div className="absolute inset-0 rounded-[34px] border border-white/6 bg-white/[0.01]" />

              {HERO_POSTERS.map((poster) => (
                <HeroMomentCard key={poster.movie} {...poster} />
              ))}

              <div className="absolute bottom-6 left-6 right-6 ml-auto max-w-[420px] rounded-[28px] border border-white/8 bg-black/50 p-5 backdrop-blur-xl">
                <div className="mb-4 flex items-center justify-between">
                  <div className="text-[11px] font-semibold uppercase tracking-[0.18em] text-white/42">
                    {statusLabel}
                  </div>
                  <div className="rounded-full border border-white/10 bg-white/[0.04] px-3 py-1 text-[12px] font-medium text-white/76">
                    {phase === "results" ? `${previewScenes[0]?.confidence ?? 0}% match` : "AI"}
                  </div>
                </div>

                <div className="rounded-[22px] border border-white/8 bg-white/[0.04] px-4 py-3">
                  <div className="flex items-center gap-3">
                    <Search className="h-4 w-4 flex-shrink-0 text-white/48" />
                    <div className="min-w-0 flex-1 text-[15px] font-medium text-white">
                      {query ? (
                        <span className="line-clamp-2">{query}</span>
                      ) : (
                        <span className="text-white/32">Опишите сцену своими словами</span>
                      )}
                      {phase === "typing" && (
                        <span className="ml-1 inline-block h-[18px] w-[2px] animate-pulse bg-primary align-middle" />
                      )}
                    </div>
                  </div>
                </div>

                <div className="mt-4 space-y-2.5">
                  {previewScenes.map((scene, index) => (
                    <div
                      key={`${scene.movie}-${scene.timestamp}-preview`}
                      className={`flex items-center gap-3 rounded-[18px] border px-4 py-3 transition-all duration-300 ${
                        phase === "results" && index === 0
                          ? "border-emerald-500/22 bg-emerald-500/10"
                          : "border-white/8 bg-white/[0.03]"
                      }`}
                    >
                      <div
                        className={`flex h-9 min-w-[56px] items-center justify-center rounded-[12px] text-[13px] font-semibold ${
                          scene.confidence >= 90
                            ? "bg-emerald-500 text-white"
                            : scene.confidence >= 70
                              ? "bg-primary text-white"
                              : "bg-amber-500 text-black"
                        }`}
                      >
                        {scene.confidence}%
                      </div>
                      <div className="min-w-0 flex-1">
                        <div className="truncate text-[14px] font-medium text-white">
                          {scene.movie}
                        </div>
                        <div className="text-[12px] text-white/45">{scene.timestamp}</div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </section>
      </div>

      <div ref={composerRef} className="relative px-6 md:px-14">
        <div className="mx-auto max-w-[1200px]">
          <div className="overflow-hidden rounded-[30px] border border-white/8 bg-[#111111]/80 shadow-[0_24px_80px_rgba(0,0,0,0.34)] backdrop-blur-2xl">
            <div className="border-b border-white/8 px-5 py-4 md:px-7">
              <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
                <div>
                  <div className="text-[12px] font-semibold uppercase tracking-[0.18em] text-white/42">
                    AI Поиск
                  </div>
                  <div className="mt-1 text-[20px] font-semibold text-white">
                    Введите запрос или выберите пример
                  </div>
                </div>

                {phase === "typing" && (
                  <div className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/[0.04] px-4 py-2 text-[13px] font-medium text-white/78">
                    <Sparkles className="h-3.5 w-3.5 text-primary" />
                    Печатаем пример
                  </div>
                )}

                {phase === "searching" && (
                  <div className="inline-flex items-center gap-2 rounded-full border border-primary/20 bg-primary/10 px-4 py-2 text-[13px] font-medium text-white">
                    <div className="h-4 w-4 rounded-full border-2 border-primary border-t-transparent animate-spin" />
                    Ищем совпадения
                  </div>
                )}

                {phase === "results" && (
                  <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/20 bg-emerald-500/10 px-4 py-2 text-[13px] font-medium text-emerald-300">
                    <Film className="h-4 w-4" />
                    {currentScenes.length} сцен найдено
                  </div>
                )}
              </div>
            </div>

            <div className="p-5 md:p-7">
              <form onSubmit={handleSubmit}>
                <div
                  className={`rounded-[28px] border p-3 transition-all duration-300 md:p-4 ${
                    phase === "searching" || phase === "typing"
                      ? "border-primary/30 bg-primary/10 shadow-[0_0_0_1px_rgba(123,47,191,0.24)]"
                      : phase === "results"
                        ? "border-white/12 bg-white/[0.04]"
                        : "border-white/10 bg-white/[0.035]"
                  }`}
                >
                  <div className="flex flex-col gap-4 md:flex-row md:items-center">
                    <div className="flex h-12 w-12 items-center justify-center rounded-[18px] border border-white/10 bg-black/40">
                      <Search className="h-5 w-5 text-white/80" />
                    </div>

                    <div className="min-w-0 flex-1">
                      <label htmlFor="okko-ai-search" className="sr-only">
                        Запрос для AI Поиска
                      </label>
                      <input
                        id="okko-ai-search"
                        ref={inputRef}
                        value={query}
                        onFocus={() => clearTimers()}
                        onChange={(event) => {
                          clearTimers();
                          setQuery(event.target.value);
                          setPhase(event.target.value.trim() ? "ready" : "idle");
                          setShowResults(false);
                        }}
                        placeholder="Например: парень кричит, что он король мира, стоя на корабле"
                        className="w-full bg-transparent text-[18px] font-medium text-white outline-none placeholder:text-white/30 md:text-[20px]"
                      />
                    </div>

                    <button
                      type="submit"
                      className="inline-flex h-[54px] items-center justify-center gap-2 rounded-[18px] bg-primary px-5 text-[15px] font-semibold text-white transition-transform duration-200 hover:scale-[1.01] hover:bg-primary/90"
                    >
                      Найти
                      <ArrowRight className="h-4 w-4" />
                    </button>
                  </div>
                </div>
              </form>

              <div className="mt-4 flex flex-wrap gap-2">
                {SEARCH_EXAMPLES.map((example, index) => (
                  <button
                    key={example.title}
                    onClick={() => handleExampleClick(index)}
                    className={`rounded-full border px-4 py-2 text-left text-[13px] font-medium transition-all duration-200 ${
                      activeExample === index && (phase === "typing" || query === example.query)
                        ? "border-primary/40 bg-primary/14 text-white"
                        : "border-white/8 bg-white/[0.03] text-white/66 hover:border-white/14 hover:bg-white/[0.05] hover:text-white"
                    }`}
                  >
                    {example.title}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>

      <div className="relative mx-auto mt-6 max-w-[1200px] px-6 md:px-14">
        <div
          className={`transition-all duration-500 ${
            showResults ? "opacity-100" : "opacity-0 pointer-events-none"
          }`}
        >
          <div className="mb-5 flex items-center gap-2">
            <Clapperboard className="h-4 w-4 text-white/52" />
            <h2 className="text-[16px] font-semibold text-white">Найденные сцены</h2>
          </div>

          <div className="grid grid-cols-1 gap-[14px] overflow-visible pb-16 md:grid-cols-2 lg:grid-cols-3">
            {currentScenes.map((scene, i) => (
              <SceneCard
                key={`${queryIndex}-${scene.movie}-${scene.timestamp}`}
                scene={scene}
                index={i}
                showResults={showResults}
              />
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};

export default OkkoAISearch;

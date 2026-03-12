import { useState, useEffect, useRef } from "react";
import * as React from "react";
import { Search, Sparkles, Film, Clapperboard, VolumeX, Bookmark } from "lucide-react";
import okkoBrand from "@/assets/okko-brand.png";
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

const QUERIES = [
  "Парень раскинул руки на корабле и кричит что он король мира",
  "Грустный момент в мультике, старик вспоминает жизнь с женой",
  "Чувак стоит под дождём в каком-то неоновом городе и философствует",
  "Взрыв атомной бомбы, учёный в шоке от того что создал",
  "Гигантский червь в пустыне, парень едет на нём верхом",
];

const SUGGESTIONS = [
  { icon: "🚢", text: "Культовая сцена на корабле" },
  { icon: "🥺", text: "Самый грустный момент в мультике" },
  { icon: "🌧️", text: "Философия под дождём" },
  { icon: "💥", text: "Взрыв, изменивший мир" },
  { icon: "🐛", text: "Эпичная сцена в пустыне" },
];

const OkkoAISearch = () => {
  const [query, setQuery] = useState("");
  const [phase, setPhase] = useState<"idle" | "typing" | "searching" | "results">("idle");
  const [queryIndex, setQueryIndex] = useState(0);
  const [showResults, setShowResults] = useState(false);
  const [showHero, setShowHero] = useState(true);
  const timerRefs = useRef<number[]>([]);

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

  const runDemo = React.useCallback(
    (idx: number) => {
      clearTimers();
      const currentQuery = QUERIES[idx] ?? "";
      setShowHero(false);
      setPhase("typing");
      setShowResults(false);
      setQuery("");

      let i = 0;
      const typeNext = () => {
        if (i < currentQuery.length) {
          setQuery(currentQuery.slice(0, i + 1));
          i++;
          addTimer(typeNext, 30 + Math.random() * 20);
        } else {
          addTimer(() => setPhase("searching"), 400);
          addTimer(() => {
            setPhase("results");
            setShowResults(true);
          }, 2000);
        }
      };
      addTimer(typeNext, 300);
    },
    [addTimer, clearTimers],
  );

  const demoIndexRef = useRef(0);

  const runDemoCycle = React.useCallback(
    (idx: number) => {
      demoIndexRef.current = idx;
      setQueryIndex(idx);
      runDemo(idx);
      // Schedule next demo after results are shown for 6 seconds
      addTimer(() => {
        const next = (idx + 1) % QUERIES.length;
        runDemoCycle(next);
      }, 10000);
    },
    [addTimer, runDemo],
  );

  useEffect(() => {
    const t = addTimer(() => runDemoCycle(0), 3000);
    return () => clearTimeout(t);
  }, [addTimer, runDemoCycle]);

  const handleSuggestionClick = React.useCallback(
    (idx: number) => {
      setQueryIndex(idx);
      runDemo(idx);
    },
    [runDemo],
  );

  const currentScenes = ALL_SCENES[queryIndex] ?? ALL_SCENES[0] ?? [];

  return (
    <div className="pt-[60px] min-h-screen" style={{ background: "#0a0a0a" }}>
      {/* Hero section */}
      <div
        className={`transition-all duration-700 overflow-hidden ${
          showHero ? "max-h-[500px] opacity-100" : "max-h-0 opacity-0"
        }`}
      >
        <div className="flex flex-col items-center justify-center pt-16 pb-10 px-6">
          <img
            src={okkoBrand}
            alt="Okko"
            className="h-[90px] w-auto mb-8 anim-fade-up drop-shadow-[0_0_40px_rgba(123,47,190,0.15)]"
            draggable={false}
          />

          <div
            className="flex items-center gap-2 mb-3 anim-fade-up"
            style={{ animationDelay: "0.1s" }}
          >
            <Sparkles className="w-5 h-5 text-primary" />
            <span className="text-[13px] font-semibold uppercase tracking-[0.15em] text-primary">
              Video RAG
            </span>
          </div>

          <h1
            className="text-[32px] font-bold text-foreground text-center mb-3 anim-fade-up"
            style={{ animationDelay: "0.15s" }}
          >
            Найди любой момент из фильма
          </h1>
          <p
            className="text-[15px] text-muted-foreground text-center max-w-[480px] leading-relaxed mb-10 anim-fade-up"
            style={{ animationDelay: "0.2s" }}
          >
            Опишите сцену своими словами — ИИ найдёт точный момент с таймкодом и&nbsp;возможностью
            сразу начать просмотр
          </p>

          {/* Suggestion chips */}
          <div
            className="flex flex-wrap justify-center gap-2 max-w-[600px] anim-fade-up"
            style={{ animationDelay: "0.3s" }}
          >
            {SUGGESTIONS.map((s, i) => (
              <button
                key={s.text}
                onClick={() => handleSuggestionClick(i)}
                className="flex items-center gap-1.5 px-4 py-2 rounded-full bg-secondary/60 hover:bg-secondary text-[13px] text-foreground/80 hover:text-foreground transition-all duration-200 hover:scale-[1.03]"
              >
                <span>{s.icon}</span>
                <span>{s.text}</span>
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Search bar */}
      <div className="px-6 md:px-14 max-w-[900px] mx-auto">
        {!showHero && (
          <div className="mb-2 anim-fade-up">
            <button
              onClick={() => {
                clearTimers();
                setShowHero(true);
                setPhase("idle");
                setShowResults(false);
                setQuery("");
              }}
              className="flex items-center gap-2 text-[13px] text-muted-foreground hover:text-foreground transition-colors mb-4"
            >
              <Sparkles className="w-3.5 h-3.5 text-primary" />
              <span>AI Поиск по сценам</span>
            </button>
          </div>
        )}

        <div className="anim-fade-up" style={{ animationDelay: showHero ? "0.35s" : "0s" }}>
          <div
            className={`flex items-center gap-3 h-[52px] px-5 rounded-2xl transition-all duration-300 ${
              phase === "searching"
                ? "bg-secondary ring-2 ring-primary/30 shadow-[0_0_30px_rgba(123,47,190,0.1)]"
                : phase === "results"
                  ? "bg-secondary ring-1 ring-border"
                  : "bg-secondary"
            }`}
          >
            <Search className="w-[18px] h-[18px] text-muted-foreground flex-shrink-0" />
            <div className="flex-1 text-[15px] overflow-hidden">
              {query ? (
                <span className="text-foreground">{query}</span>
              ) : (
                <span className="text-muted-foreground">Опишите момент из фильма...</span>
              )}
              {phase === "typing" && (
                <span className="inline-block w-[2px] h-[17px] bg-primary ml-px anim-blink align-text-bottom" />
              )}
            </div>
            {phase === "searching" && (
              <div className="flex items-center gap-2 flex-shrink-0">
                <div className="w-4 h-4 border-2 border-primary border-t-transparent rounded-full animate-spin" />
                <span className="text-[13px] text-primary font-medium">
                  Ищем по 10 000+ фильмов...
                </span>
              </div>
            )}
            {phase === "results" && (
              <div className="flex items-center gap-1.5 flex-shrink-0">
                <Film className="w-3.5 h-3.5 text-emerald-500" />
                <span className="text-[13px] text-emerald-500 font-medium">
                  {currentScenes.length}{" "}
                  {currentScenes.length === 1
                    ? "сцена"
                    : currentScenes.length < 5
                      ? "сцены"
                      : "сцен"}
                </span>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* How it works */}
      {showHero && (
        <div
          className="px-6 md:px-14 max-w-[900px] mx-auto mt-10 anim-fade-up"
          style={{ animationDelay: "0.4s" }}
        >
          <div className="flex items-center gap-8 justify-center text-[13px] text-muted-foreground">
            <div className="flex items-center gap-2">
              <div className="w-6 h-6 rounded-full bg-secondary flex items-center justify-center text-[11px] font-bold text-primary">
                1
              </div>
              <span>Опишите сцену</span>
            </div>
            <div className="w-8 h-px bg-border" />
            <div className="flex items-center gap-2">
              <div className="w-6 h-6 rounded-full bg-secondary flex items-center justify-center text-[11px] font-bold text-primary">
                2
              </div>
              <span>ИИ найдёт момент</span>
            </div>
            <div className="w-8 h-px bg-border" />
            <div className="flex items-center gap-2">
              <div className="w-6 h-6 rounded-full bg-secondary flex items-center justify-center text-[11px] font-bold text-primary">
                3
              </div>
              <span>Смотрите с таймкода</span>
            </div>
          </div>
        </div>
      )}

      {/* Results */}
      <div className="px-6 md:px-14 max-w-[1200px] mx-auto mt-8">
        <div
          className={`transition-all duration-500 ${
            showResults ? "opacity-100" : "opacity-0 pointer-events-none"
          }`}
        >
          <div className="flex items-center gap-2 mb-5">
            <Clapperboard className="w-4 h-4 text-muted-foreground" />
            <h2 className="text-[16px] font-semibold text-foreground">Найденные сцены</h2>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-[14px] pb-16 overflow-visible">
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

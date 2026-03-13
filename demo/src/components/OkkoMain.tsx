import * as React from "react";
import {
  CalendarDays,
  ChevronRight,
  Film,
  MonitorPlay,
  Newspaper,
  Radio,
  Sparkles,
  Store,
  Trophy,
  Tv,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";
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
import sceneBladerunner from "@/assets/scene-bladerunner.jpg";
import sceneDune from "@/assets/scene-dune.jpg";
import sceneOppenheimer from "@/assets/scene-oppenheimer.jpg";
import sceneTitanic from "@/assets/scene-titanic.jpg";
import sceneUp from "@/assets/scene-up.jpg";

export type OkkoSection = "home" | "channels" | "sport" | "catalog" | "store" | "media" | "kids";

interface OkkoMainProps {
  section: OkkoSection;
}

type RailCardItem = {
  title: string;
  image: string;
  badges?: string[];
  meta?: string[];
  rating?: string;
  accent?: "purple" | "green";
  price?: string;
};

const homeChips: Array<{ label: string; icon?: LucideIcon; accent?: "red" | "pink" }> = [
  { label: "Фильмы", icon: Film },
  { label: "ТНТ" },
  { label: "Amediateka" },
  { label: "Сериалы", accent: "red" },
  { label: "Спорт", icon: Trophy },
  { label: "START" },
  { label: "Каналы", icon: Tv },
  { label: "Мультфильмы", accent: "pink" },
] as const;

const seriesRail: RailCardItem[] = [
  {
    title: "Встать на ноги",
    image: series1,
    badges: ["НОВАЯ СЕРИЯ"],
    rating: "8.1",
    meta: ["2026", "Драма", "1 сезон", "18+"],
    accent: "green",
  },
  {
    title: "Праздники",
    image: series2,
    badges: ["ПРЕМЬЕРА"],
    rating: "7.7",
    meta: ["2025", "Комедия", "2 сезона", "16+"],
    accent: "purple",
  },
  {
    title: "Мотай!",
    image: series3,
    badges: ["НОВАЯ СЕРИЯ", "ПРЕМЬЕРА"],
    rating: "8.4",
    meta: ["2026", "Комедия", "1 сезон", "18+"],
    accent: "green",
  },
  {
    title: "Солнце, море, два ствола",
    image: series4,
    badges: ["НОВАЯ СЕРИЯ"],
    rating: "7.9",
    meta: ["2025", "Комедия", "1 сезон", "18+"],
    accent: "green",
  },
  {
    title: "Секс. До и после",
    image: series5,
    badges: ["OKKO"],
    rating: "7.8",
    meta: ["2025", "Драма", "1 сезон", "18+"],
    accent: "purple",
  },
];

const movieRail: RailCardItem[] = [
  { title: "Трофей", image: poster1 },
  { title: "Завербованный", image: poster2 },
  { title: "Возвращение в Сайлент Хилл", image: poster3 },
  { title: "Волчок", image: poster4 },
  { title: "Дикий робот", image: poster5 },
  { title: "Последний дом", image: poster6 },
];

const collectionsRail: RailCardItem[] = [
  { title: "Что смотреть после «На льду»", image: okkoHero, badges: ["КОЛЛЕКЦИЯ"] },
  {
    title: "Неисправимые трудоголики",
    image: sceneDune,
    badges: ["КОЛЛЕКЦИЯ"],
  },
  {
    title: "Кино от женщин-режиссёров",
    image: sceneTitanic,
    badges: ["КОЛЛЕКЦИЯ"],
  },
  { title: "Премия «Оскар»", image: sceneOppenheimer, badges: ["КОЛЛЕКЦИЯ"] },
];

const storeRail: RailCardItem[] = [
  { title: "Бледекс", image: poster3, price: "ОТ 199 ₽" },
  { title: "Бабушка на миллион", image: poster2, price: "ОТ 99 ₽" },
  { title: "Вечность", image: series2, price: "ОТ 349 ₽" },
  { title: "Семейство Клаус", image: poster5, price: "ОТ 99 ₽" },
  { title: "Дружба и честь", image: poster1, price: "ОТ 99 ₽" },
];

const mediaChips = [
  "Статьи",
  "Рецензии",
  "Новости",
  "Подборки",
  "Оскар-2026",
  "Лучшие фильмы 2025",
  "Лучшие сериалы 2025",
] as const;

const mediaColumns = [
  {
    title: "Интересное",
    lead: "Главные сериальные релизы и премьеры недели",
    image: sceneBladerunner,
    subTitle: "Собрали всё, что стоит добавить в очередь прямо сейчас.",
  },
  {
    title: "Подборки",
    lead: "Фильмы, после которых хочется спорить и обсуждать",
    image: okkoHero,
    subTitle: "Редакция Okko собрала тематические коллекции под разное настроение.",
  },
  {
    title: "Новости кино",
    lead: "Большие трейлеры, даты релизов и свежие кастинги",
    image: sceneOppenheimer,
    subTitle: "Коротко и по делу: что происходит в индустрии прямо сейчас.",
  },
] as const;

const catalogTiles = [
  {
    title: "Фильмы",
    images: [poster1, sceneTitanic, poster6],
  },
  {
    title: "Сериалы",
    images: [series2, series5, okkoHero],
  },
  {
    title: "Мультфильмы",
    images: [poster5, sceneUp, series1],
  },
  {
    title: "Фитнес",
    images: [poster2, series4, poster3],
  },
] as const;

const channelGroups = [
  {
    title: "Эфир сейчас",
    channels: [
      ["Okko Хиты", "20:00", "На льду"],
      ["Amediateka 1", "20:30", "Территория"],
      ["START", "21:00", "Кибердеревня"],
      ["viju TV1000", "21:15", "Интерстеллар"],
    ],
  },
  {
    title: "Спецподборка",
    channels: [
      ["Мосфильм", "весь день", "Советская классика"],
      ["MMA TV", "22:00", "Лучшие бои недели"],
      ["Матч Премьер", "19:45", "Футбол LIVE"],
      ["Ani", "18:40", "Семейный блок"],
    ],
  },
] as const;

const sportFilters = [
  { label: "Календарь трансляций", icon: CalendarDays },
  { label: "Футбол", icon: Trophy },
  { label: "Баскетбол", icon: Trophy },
  { label: "Фигурное катание", icon: Trophy },
  { label: "Зимние виды спорта", icon: Trophy },
  { label: "Биатлон", icon: Trophy },
] as const;

const sportEvents = [
  {
    title: "Футбол",
    subtitle: "Круглосуточный канал с матчами, аналитикой и обзорами",
    badge: "LIVE",
  },
  {
    title: "Баскетбол",
    subtitle: "Матчи Евролиги, НБА и лучшие хайлайты дня",
    badge: "СЕГОДНЯ",
  },
  {
    title: "Фигурное катание",
    subtitle: "Соревнования, архив и прокаты в 4K",
    badge: "ПОДБОРКА",
  },
] as const;

const kidsRail: RailCardItem[] = [
  {
    title: "Семейный вечер",
    image: poster5,
    badges: ["ДЛЯ ВСЕЙ СЕМЬИ"],
  },
  {
    title: "Приключения для малышей",
    image: sceneUp,
    badges: ["0+"],
  },
  {
    title: "Добрые мультфильмы",
    image: series1,
    badges: ["6+"],
  },
  {
    title: "Музыкальные истории",
    image: series3,
    badges: ["6+"],
  },
];

const sectionClassName = "mx-auto max-w-[1400px] px-6 md:px-8";

const chipClassName =
  "inline-flex items-center gap-2 rounded-[18px] border border-white/8 bg-[#17171d] px-5 py-3 text-[15px] font-semibold text-white/84";

const SectionHeading = ({
  title,
  actionLabel = "Смотреть всё",
}: {
  title: string;
  actionLabel?: string;
}) => (
  <div className="mb-4 flex items-center justify-between gap-4">
    <h2 className="text-[34px] font-semibold tracking-[-0.04em] text-white">{title}</h2>
    <button className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/[0.03] px-4 py-2 text-[14px] font-semibold text-white/72 transition-colors hover:border-white/18 hover:text-white">
      {actionLabel}
      <ChevronRight className="h-4 w-4" />
    </button>
  </div>
);

const WideRail = ({ items }: { items: RailCardItem[] }) => (
  <div className="flex gap-4 overflow-x-auto pb-2 no-scrollbar">
    {items.map((item) => (
      <article
        key={item.title}
        className="group relative min-w-[290px] flex-1 overflow-hidden rounded-[10px] border border-white/8 bg-[#111114] transition-[transform,box-shadow,border-color] duration-300 ease-out hover:-translate-y-1.5 hover:scale-[1.03] hover:border-white/16 hover:shadow-[0_0_20px_rgba(0,0,0,0.7)]"
      >
        <div className="relative aspect-[16/9] overflow-hidden">
          <img
            src={item.image}
            alt={item.title}
            className="h-full w-full object-cover transition-transform duration-500 group-hover:scale-[1.03]"
          />
          <div className="absolute inset-0 bg-gradient-to-t from-black via-black/5 to-transparent" />
          {item.badges && (
            <div className="absolute left-4 top-4 flex flex-wrap gap-2">
              {item.badges.map((badge) => (
                <span
                  key={`${item.title}-${badge}`}
                  className={`rounded-md px-2.5 py-1 text-[11px] font-bold uppercase tracking-[0.04em] text-white ${
                    badge === "ПРЕМЬЕРА" || badge === "OKKO"
                      ? "bg-[#7d65ee]"
                      : badge === "КОЛЛЕКЦИЯ"
                        ? "bg-white text-black"
                        : "bg-[#16a34a]"
                  }`}
                >
                  {badge}
                </span>
              ))}
            </div>
          )}

          {item.price && (
            <span className="absolute left-4 top-4 rounded-md bg-black/78 px-3 py-1 text-[12px] font-bold text-white">
              {item.price}
            </span>
          )}

          <div className="absolute inset-x-0 bottom-0 p-4">
            <div className="space-y-2">
              <div className="text-[24px] font-semibold tracking-[-0.04em] text-white">
                {item.title}
              </div>
              {(item.rating || item.meta) && (
                <div className="flex flex-wrap items-center gap-2 text-[13px] text-white/72">
                  {item.rating && (
                    <span className="rounded-md bg-[#16a34a] px-2 py-0.5 font-bold text-white">
                      {item.rating}
                    </span>
                  )}
                  {item.meta?.map((entry) => (
                    <span key={`${item.title}-${entry}`}>{entry}</span>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      </article>
    ))}
  </div>
);

const PosterRail = ({ items }: { items: RailCardItem[] }) => (
  <div className="flex gap-4 overflow-x-auto pb-2 no-scrollbar">
    {items.map((item) => (
      <article
        key={item.title}
        className="group min-w-[184px] max-w-[184px] transition-[transform,box-shadow] duration-300 ease-out hover:-translate-y-1.5 hover:scale-[1.03]"
      >
        <div className="overflow-hidden rounded-[10px] border border-white/8 bg-[#111114] transition-[border-color,box-shadow] duration-300 group-hover:border-white/16 group-hover:shadow-[0_0_20px_rgba(0,0,0,0.7)]">
          <div className="aspect-[2/3] overflow-hidden">
            <img
              src={item.image}
              alt={item.title}
              className="h-full w-full object-cover transition-transform duration-500 hover:scale-[1.03]"
            />
          </div>
        </div>
        <div className="mt-3 text-[16px] font-medium text-white/88">{item.title}</div>
      </article>
    ))}
  </div>
);

const newReleasesRail: RailCardItem[] = [
  {
    title: "Горничная",
    image: poster4,
    badges: ["ПРЕМЬЕРА"],
    rating: "7.6",
    meta: ["2025", "Триллеры", "18+"],
  },
  {
    title: "Дюна: Часть вторая",
    image: sceneDune,
    badges: ["НОВИНКА"],
    rating: "8.6",
    meta: ["2024", "Фантастика", "16+"],
  },
  {
    title: "Оппенгеймер",
    image: sceneOppenheimer,
    rating: "8.5",
    meta: ["2023", "Биография", "18+"],
  },
  {
    title: "Бегущий по лезвию 2049",
    image: sceneBladerunner,
    rating: "8.0",
    meta: ["2017", "Фантастика", "18+"],
  },
  {
    title: "Дикий робот",
    image: poster5,
    badges: ["НОВИНКА"],
    rating: "8.2",
    meta: ["2024", "Мультфильм", "6+"],
  },
  { title: "Вверх", image: sceneUp, rating: "8.3", meta: ["2009", "Мультфильм", "0+"] },
];

const continueWatchingRail: RailCardItem[] = [
  { title: "Встать на ноги", image: series1, meta: ["4 серия", "Драма"] },
  { title: "Мотай!", image: series3, meta: ["2 серия", "Комедия"] },
  { title: "Титаник", image: sceneTitanic, meta: ["01:24:10", "Драма"] },
  { title: "Праздники", image: series2, meta: ["6 серия", "Комедия"] },
  { title: "Секс. До и после", image: series5, meta: ["3 серия", "Драма"] },
];

const HomePage = () => (
  <div className="bg-black pb-16 pt-[92px]">
    {/* ── Hero banner ── */}
    <section className="relative w-full overflow-hidden">
      <div className="relative h-[520px] w-full md:h-[560px]">
        <img src={okkoHero} alt="На льду" className="h-full w-full object-cover" />
        <div className="absolute inset-0 bg-gradient-to-t from-black via-black/30 to-transparent" />
        <div className="absolute inset-0 bg-gradient-to-r from-black/70 via-transparent to-transparent" />
        <div className="absolute left-5 top-5 flex flex-wrap gap-2 md:left-12 md:top-8">
          <span className="rounded-md bg-[#7d65ee] px-3 py-1 text-[13px] font-bold uppercase text-white">
            НОВАЯ СЕРИЯ
          </span>
          <span className="rounded-md bg-[#7d65ee] px-3 py-1 text-[13px] font-bold uppercase text-white">
            ПРЕМЬЕРА
          </span>
        </div>
        <div className="absolute inset-x-0 bottom-0 p-6 md:p-12">
          <div className="mx-auto max-w-[1400px]">
            <div className="mb-4 max-w-[420px] text-[52px] font-semibold leading-[0.92] tracking-[-0.04em] text-white md:text-[72px]">
              На льду
            </div>
            <p className="mb-5 max-w-[480px] text-[16px] leading-[1.5] text-white/60 md:text-[18px]">
              Детективная драма о давнем преступлении и сегодняшних секретах маленького города.
            </p>
            <div className="flex flex-wrap items-center gap-3 text-[15px] font-medium text-white/72">
              <span className="rounded-md bg-[#16a34a] px-2.5 py-1 font-bold text-white">7.9</span>
              <span>2026</span>
              <span>Драмы</span>
              <span>1 сезон</span>
              <span>18+</span>
            </div>
            <div className="mt-6 flex gap-3">
              <button className="inline-flex h-12 items-center gap-2 rounded-[10px] bg-[#7d65ee] px-8 text-[16px] font-semibold text-white transition-colors hover:bg-[#8b76f0]">
                Смотреть
              </button>
              <button className="inline-flex h-12 items-center gap-2 rounded-[10px] border border-white/16 bg-white/8 px-6 text-[16px] font-semibold text-white transition-colors hover:bg-white/14">
                Трейлер
              </button>
            </div>
          </div>
        </div>
      </div>
    </section>

    {/* ── Chips ── */}
    <section className={`${sectionClassName} mt-7`}>
      <div className="flex gap-3 overflow-x-auto pb-1 no-scrollbar">
        {homeChips.map((chip) => {
          const Icon = chip.icon;
          const accentClassName =
            chip.accent === "red"
              ? "bg-[#d31123] text-white"
              : chip.accent === "pink"
                ? "bg-[linear-gradient(90deg,#c84ec9,#9f5df8)] text-white"
                : "bg-[#17171d] text-white/84";

          return (
            <button key={chip.label} className={`${chipClassName} ${accentClassName}`}>
              {Icon ? <Icon className="h-4 w-4" /> : null}
              <span>{chip.label}</span>
            </button>
          );
        })}
      </div>
    </section>

    {/* ── Continue watching ── */}
    <section className={`${sectionClassName} mt-10`}>
      <SectionHeading title="Продолжить просмотр" />
      <WideRail items={continueWatchingRail} />
    </section>

    {/* ── Top series ── */}
    <section className={`${sectionClassName} mt-12`}>
      <SectionHeading title="Сериалы в топе" />
      <WideRail items={seriesRail} />
    </section>

    {/* ── Top movies ── */}
    <section className={`${sectionClassName} mt-12`}>
      <SectionHeading title="Фильмы в топе" />
      <PosterRail items={movieRail} />
    </section>

    {/* ── New releases ── */}
    <section className={`${sectionClassName} mt-12`}>
      <SectionHeading title="Новинки" />
      <PosterRail items={newReleasesRail} />
    </section>

    {/* ── Collections ── */}
    <section className={`${sectionClassName} mt-12`}>
      <SectionHeading title="Подборки" />
      <WideRail items={collectionsRail} />
    </section>
  </div>
);

const CatalogPage = () => (
  <div className="bg-black pb-16 pt-[112px]">
    <section className={sectionClassName}>
      <div className="grid gap-4 xl:grid-cols-4">
        {catalogTiles.map((tile) => (
          <article
            key={tile.title}
            className="relative min-h-[320px] overflow-hidden rounded-[16px] border border-white/8 bg-[#15151a] p-6"
          >
            <h1 className="text-[28px] font-semibold tracking-[-0.04em] text-white">
              {tile.title}
            </h1>
            <div className="absolute inset-x-0 bottom-0 flex translate-y-7 items-end justify-center gap-2 px-4">
              {tile.images.map((image, index) => (
                <div
                  key={`${tile.title}-${image}`}
                  className={`overflow-hidden rounded-[18px] border border-white/10 shadow-[0_20px_45px_rgba(0,0,0,0.35)] ${
                    index === 1 ? "z-20 h-[240px] w-[152px] rotate-[-3deg]" : "h-[200px] w-[128px]"
                  } ${index === 0 ? "translate-x-6 rotate-[-10deg]" : ""} ${
                    index === 2 ? "-translate-x-6 rotate-[9deg]" : ""
                  }`}
                >
                  <img src={image} alt="" className="h-full w-full object-cover" />
                </div>
              ))}
            </div>
          </article>
        ))}
      </div>

      <div className="mt-5 flex justify-center">
        <button className="rounded-[20px] bg-white/14 px-6 py-4 text-[20px] font-semibold text-white transition-colors hover:bg-white/20">
          Показать больше
        </button>
      </div>
    </section>

    <section className={`${sectionClassName} mt-12`}>
      <SectionHeading title="Подборки" />
      <WideRail items={collectionsRail} />
    </section>
  </div>
);

const MediaPage = () => (
  <div className="bg-black pb-16 pt-[112px]">
    <section className={sectionClassName}>
      <div className="relative overflow-hidden rounded-[16px] border border-white/8 bg-black px-8 py-10">
        <div className="absolute inset-0 opacity-35">
          <img src={okkoHero} alt="" className="h-full w-full object-cover" />
        </div>
        <div className="absolute inset-0 bg-[linear-gradient(90deg,#050505_0%,rgba(5,5,5,0.82)_46%,rgba(5,5,5,0.2)_100%)]" />
        <div className="relative max-w-[560px]">
          <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/[0.03] px-3 py-1.5 text-[12px] font-semibold uppercase tracking-[0.16em] text-white/64">
            <Newspaper className="h-4 w-4" />
            Медиа
          </div>
          <h1 className="max-w-[10ch] text-[64px] font-semibold leading-[0.92] tracking-[-0.06em] text-white">
            Родители, дети и клубок интриг
          </h1>
          <p className="mt-4 max-w-[460px] text-[20px] leading-[1.45] text-white/68">
            Детективная драма «На льду» о давнем преступлении и сегодняшних секретах.
          </p>
          <div className="mt-8 flex flex-wrap items-center gap-12 text-[18px] font-medium text-white/76">
            <span>Рецензия</span>
            <span>Максим Ершов</span>
          </div>
        </div>
      </div>
    </section>

    <section className={`${sectionClassName} mt-7`}>
      <div className="flex gap-3 overflow-x-auto pb-1 no-scrollbar">
        {mediaChips.map((chip) => (
          <button key={chip} className={chipClassName}>
            {chip}
          </button>
        ))}
      </div>
    </section>

    <section className={`${sectionClassName} mt-12 grid gap-8 xl:grid-cols-3`}>
      {mediaColumns.map((column) => (
        <article key={column.title}>
          <h2 className="border-b border-white/10 pb-3 text-[32px] font-semibold tracking-[-0.04em] text-white">
            {column.title}
          </h2>
          <div className="mt-6 overflow-hidden rounded-[12px] border border-white/8 bg-[#111114]">
            <img
              src={column.image}
              alt={column.lead}
              className="aspect-[16/10] w-full object-cover"
            />
          </div>
          <div className="mt-5 text-[28px] font-semibold leading-[1.08] tracking-[-0.04em] text-white">
            {column.lead}
          </div>
          <p className="mt-3 text-[17px] leading-[1.6] text-white/64">{column.subTitle}</p>
        </article>
      ))}
    </section>
  </div>
);

const SportPage = () => (
  <div className="bg-black pb-16 pt-[112px]">
    <section className={sectionClassName}>
      <div className="overflow-hidden rounded-[16px] border border-white/8 bg-[radial-gradient(circle_at_45%_35%,rgba(76,81,191,0.78),rgba(10,10,18,0.98)_64%)] p-8">
        <div className="grid gap-8 xl:grid-cols-[minmax(0,1fr)_360px]">
          <div>
            <span className="inline-flex rounded-full bg-[#e11d48] px-3 py-1 text-[13px] font-bold text-white">
              LIVE
            </span>
            <h1 className="mt-5 max-w-[10ch] text-[58px] font-semibold leading-[0.94] tracking-[-0.06em] text-white">
              Спорт в прямом эфире и в записи
            </h1>
            <p className="mt-4 max-w-[540px] text-[19px] leading-[1.5] text-white/70">
              Календарь трансляций, тематические каналы, быстрый доступ к ключевым матчам и
              подборкам.
            </p>
          </div>

          <div className="space-y-3">
            {sportEvents.map((event) => (
              <article
                key={event.title}
                className="rounded-[10px] border border-white/10 bg-black/26 p-5 backdrop-blur-md"
              >
                <div className="mb-3 inline-flex rounded-full bg-white/10 px-3 py-1 text-[12px] font-bold text-white/84">
                  {event.badge}
                </div>
                <div className="text-[24px] font-semibold tracking-[-0.04em] text-white">
                  {event.title}
                </div>
                <p className="mt-2 text-[15px] leading-[1.55] text-white/66">{event.subtitle}</p>
              </article>
            ))}
          </div>
        </div>
      </div>
    </section>

    <section className={`${sectionClassName} mt-7`}>
      <div className="flex gap-3 overflow-x-auto pb-1 no-scrollbar">
        {sportFilters.map((filter) => {
          const Icon = filter.icon;

          return (
            <button key={filter.label} className={chipClassName}>
              <Icon className="h-4 w-4" />
              {filter.label}
            </button>
          );
        })}
      </div>
    </section>

    <section className={`${sectionClassName} mt-12 grid gap-4 xl:grid-cols-3`}>
      {sportEvents.map((event) => (
        <article
          key={`${event.title}-card`}
          className="rounded-[12px] border border-white/8 bg-[#111114] p-6"
        >
          <div className="mb-4 flex items-center gap-3 text-[13px] font-bold uppercase tracking-[0.12em] text-white/56">
            <Radio className="h-4 w-4 text-[#22c55e]" />
            {event.badge}
          </div>
          <div className="text-[30px] font-semibold tracking-[-0.05em] text-white">
            {event.title}
          </div>
          <p className="mt-3 text-[16px] leading-[1.6] text-white/62">{event.subtitle}</p>
        </article>
      ))}
    </section>
  </div>
);

const StorePage = () => (
  <div className="bg-black pb-16 pt-[112px]">
    <section className={sectionClassName}>
      <div className="mb-6 inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/[0.03] px-4 py-2 text-[13px] font-semibold uppercase tracking-[0.14em] text-white/62">
        <Store className="h-4 w-4" />
        Магазин
      </div>
      <SectionHeading title="Новое в магазине" actionLabel="Все покупки" />
      <WideRail items={storeRail} />
    </section>
  </div>
);

const ChannelsPage = () => (
  <div className="bg-black pb-16 pt-[112px]">
    <section className={sectionClassName}>
      <div className="grid gap-6 xl:grid-cols-[minmax(0,0.62fr)_minmax(0,0.38fr)]">
        <div className="rounded-[16px] border border-white/8 bg-[#111114] p-8">
          <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/[0.03] px-3 py-1.5 text-[12px] font-semibold uppercase tracking-[0.16em] text-white/64">
            <Tv className="h-4 w-4" />
            Каналы
          </div>
          <h1 className="max-w-[10ch] text-[58px] font-semibold leading-[0.94] tracking-[-0.06em] text-white">
            ТВ-каналы и эфир сейчас
          </h1>
          <p className="mt-4 max-w-[520px] text-[18px] leading-[1.55] text-white/68">
            Быстрый доступ к эфирным каналам, тематическим блокам и главному прайму дня.
          </p>
        </div>

        <div className="rounded-[16px] border border-white/8 bg-[radial-gradient(circle_at_30%_20%,rgba(125,101,238,0.22),transparent_42%),#101014] p-8">
          <div className="text-[14px] font-semibold uppercase tracking-[0.16em] text-white/48">
            Подписки
          </div>
          <div className="mt-4 space-y-3">
            {["Федеральные", "Кино и сериалы", "Спорт", "Детям", "Музыка"].map((label) => (
              <button key={label} className={`${chipClassName} w-full justify-start`}>
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>
    </section>

    <section className={`${sectionClassName} mt-10 grid gap-4 xl:grid-cols-2`}>
      {channelGroups.map((group) => (
        <article
          key={group.title}
          className="rounded-[16px] border border-white/8 bg-[#111114] p-6"
        >
          <div className="mb-5 flex items-center gap-3 text-[13px] font-bold uppercase tracking-[0.14em] text-white/50">
            <MonitorPlay className="h-4 w-4" />
            {group.title}
          </div>
          <div className="space-y-3">
            {group.channels.map(([channel, time, title]) => (
              <div
                key={`${group.title}-${channel}`}
                className="flex items-center justify-between gap-4 rounded-[20px] border border-white/8 bg-black/32 px-4 py-3"
              >
                <div>
                  <div className="text-[16px] font-semibold text-white">{channel}</div>
                  <div className="text-[14px] text-white/58">{title}</div>
                </div>
                <div className="text-[14px] font-semibold text-white/72">{time}</div>
              </div>
            ))}
          </div>
        </article>
      ))}
    </section>
  </div>
);

const KidsPage = () => (
  <div className="bg-black pb-16 pt-[112px]">
    <section className={sectionClassName}>
      <div className="overflow-hidden rounded-[16px] border border-white/8 bg-[radial-gradient(circle_at_20%_20%,rgba(125,101,238,0.25),transparent_38%),radial-gradient(circle_at_80%_20%,rgba(236,72,153,0.2),transparent_30%),#111114] p-8">
        <div className="grid items-center gap-8 xl:grid-cols-[minmax(0,0.52fr)_minmax(0,0.48fr)]">
          <div>
            <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/[0.03] px-3 py-1.5 text-[12px] font-semibold uppercase tracking-[0.16em] text-white/64">
              <Sparkles className="h-4 w-4" />
              Детям
            </div>
            <h1 className="max-w-[9ch] text-[58px] font-semibold leading-[0.94] tracking-[-0.06em] text-white">
              Добрые истории и семейные хиты
            </h1>
            <p className="mt-4 max-w-[480px] text-[18px] leading-[1.55] text-white/68">
              Собрали безопасный, яркий и понятный раздел с мультфильмами и кино для совместного
              просмотра.
            </p>
            <div className="mt-6 flex flex-wrap gap-3">
              <button className={`${chipClassName} bg-white text-black`}>0+</button>
              <button className={chipClassName}>6+</button>
              <button className={chipClassName}>Семейные</button>
              <button className={chipClassName}>Приключения</button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4">
            {kidsRail.slice(0, 4).map((item) => (
              <article
                key={item.title}
                className="overflow-hidden rounded-[10px] border border-white/10 bg-black/32"
              >
                <div className="aspect-[4/5] overflow-hidden">
                  <img src={item.image} alt={item.title} className="h-full w-full object-cover" />
                </div>
              </article>
            ))}
          </div>
        </div>
      </div>
    </section>

    <section className={`${sectionClassName} mt-12`}>
      <SectionHeading title="Смотреть вместе" />
      <WideRail items={kidsRail} />
    </section>
  </div>
);

const OkkoMain = ({ section }: OkkoMainProps) => {
  switch (section) {
    case "catalog":
      return <CatalogPage />;
    case "channels":
      return <ChannelsPage />;
    case "sport":
      return <SportPage />;
    case "store":
      return <StorePage />;
    case "media":
      return <MediaPage />;
    case "kids":
      return <KidsPage />;
    case "home":
    default:
      return <HomePage />;
  }
};

export default OkkoMain;

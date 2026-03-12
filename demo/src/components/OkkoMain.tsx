import * as React from "react";
import okkoHero from "@/assets/okko-hero-center.jpg";
import heroBg from "@/assets/hero-bg.jpg";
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

const SERIES = [
  { title: "Встать на ноги", image: series1, badges: ["НОВАЯ СЕРИЯ"], okkoOriginal: true },
  { title: "Праздники", image: series2, badges: [], okkoOriginal: false },
  { title: "Мотай!", image: series3, badges: ["НОВАЯ СЕРИЯ", "ПРЕМЬЕРА"], okkoOriginal: false },
  {
    title: "Солнце, море, два ствола",
    image: series4,
    badges: ["НОВАЯ СЕРИЯ"],
    okkoOriginal: false,
  },
  { title: "Секс. До и после", image: series5, badges: [], okkoOriginal: true },
];

const FILMS = [
  { title: "Трофей", image: poster1 },
  { title: "Завербованный", image: poster2 },
  { title: "Возвращение в Сайлент Хилл", image: poster3 },
  { title: "Волчок", image: poster4 },
  { title: "Дикий робот", image: poster5 },
  { title: "Последний дом", image: poster6 },
];

const OkkoMain = () => (
  <div className="pt-[60px] min-h-screen" style={{ background: "#0d0d0d" }}>
    {/* ====== HERO CAROUSEL — edge to edge ====== */}
    <section className="relative h-[540px] overflow-hidden">
      <div className="flex items-stretch h-full gap-[6px]">
        {/* Left slide — bleeds off left edge */}
        <div className="w-[23%] flex-shrink-0 -ml-[2%] relative overflow-hidden opacity-70 rounded-r-[12px]">
          <img src={heroBg} alt="" className="w-full h-full object-cover" />
        </div>

        {/* Center slide */}
        <div className="flex-1 relative rounded-[12px] overflow-hidden">
          <img src={okkoHero} alt="" className="w-full h-full object-cover" />
          <div className="absolute inset-0 bg-gradient-to-t from-[#0d0d0d] via-transparent to-transparent opacity-80" />

          {/* Badge */}
          <span
            className="absolute top-[20px] left-[20px] px-[12px] py-[5px] rounded-[4px] text-[12px] font-semibold text-white uppercase tracking-[0.5px]"
            style={{ background: "#7b2fbf" }}
          >
            Премьера
          </span>

          {/* Bottom info */}
          <div className="absolute bottom-[24px] left-[24px] flex items-center gap-[8px] text-[14px] text-[#ccc]">
            <span
              className="inline-flex items-center justify-center min-w-[32px] h-[24px] rounded-[4px] text-[13px] font-bold text-white px-[6px]"
              style={{ background: "#2d9e3f" }}
            >
              8.0
            </span>
            <span>2026</span>
            <span>Драмы</span>
            <span>1 сезон</span>
            <span>18+</span>
          </div>
        </div>

        {/* Right slide — bleeds off right edge */}
        <div className="w-[23%] flex-shrink-0 -mr-[2%] relative overflow-hidden opacity-70 rounded-l-[12px]">
          <img src={poster4} alt="" className="w-full h-full object-cover" />
          <div className="absolute inset-0 bg-gradient-to-t from-[#0d0d0d] via-transparent to-transparent opacity-60" />
          <span
            className="absolute top-[20px] left-[20px] px-[12px] py-[5px] rounded-[4px] text-[11px] font-semibold text-white uppercase tracking-[0.5px]"
            style={{ background: "#7b2fbf" }}
          >
            Новая серия
          </span>
          <div className="absolute bottom-[24px] left-[24px] flex items-center gap-[8px] text-[13px] text-[#ccc]">
            <span
              className="inline-flex items-center justify-center min-w-[30px] h-[22px] rounded-[4px] text-[12px] font-bold text-white px-[5px]"
              style={{ background: "#2d9e3f" }}
            >
              8.6
            </span>
            <span>2026</span>
            <span>Комедии</span>
            <span>1 сезон</span>
            <span>18+</span>
          </div>
        </div>
      </div>

      {/* Carousel dots */}
      <div className="absolute bottom-[16px] left-1/2 -translate-x-1/2 flex gap-[6px]">
        {[0, 1, 2, 3, 4].map((dot) => (
          <div
            key={`hero-dot-${dot}`}
            className="rounded-full"
            style={{
              width: dot === 1 ? 8 : 6,
              height: dot === 1 ? 8 : 6,
              background: dot === 1 ? "white" : "rgba(255,255,255,0.3)",
            }}
          />
        ))}
      </div>
    </section>

    {/* ====== Сериалы в топе ====== */}
    <section className="px-[56px] mt-[20px] mb-[24px]">
      <h2 className="text-[20px] font-bold text-white mb-[16px] cursor-pointer hover:text-[#7b2fbf] transition-colors inline-block">
        Сериалы в топе
      </h2>
      <div className="flex gap-[10px] overflow-x-auto no-scrollbar">
        {SERIES.map((item) => (
          <div
            key={item.title}
            className="flex-shrink-0 w-[calc((100%-40px)/5)] min-w-[220px] group cursor-pointer relative"
          >
            <div className="relative aspect-[16/9] rounded-[8px] overflow-hidden">
              <img
                src={item.image}
                alt={item.title}
                className="w-full h-full object-cover group-hover:scale-[1.03] transition-transform duration-300"
              />
              {/* Dark overlay for text readability */}
              <div className="absolute inset-0 bg-gradient-to-t from-black/70 via-black/20 to-transparent" />

              {/* Badges top-left */}
              <div className="absolute top-[8px] left-[8px] flex gap-[4px]">
                {item.badges.map((badge) => (
                  <span
                    key={`${item.title}-${badge}`}
                    className="px-[8px] py-[3px] rounded-[3px] text-[10px] font-bold text-white uppercase"
                    style={{ background: badge === "ПРЕМЬЕРА" ? "#7b2fbf" : "#2d9e3f" }}
                  >
                    {badge}
                  </span>
                ))}
              </div>

              {/* Okko original badge top-right */}
              {item.okkoOriginal && (
                <div
                  className="absolute top-[8px] right-[8px] w-[24px] h-[24px] rounded-[4px] flex items-center justify-center text-[11px] font-bold text-white"
                  style={{ background: "#7b2fbf" }}
                >
                  Ö
                </div>
              )}

              {/* Title overlaid on image */}
              <div className="absolute bottom-[10px] left-[10px] right-[10px]">
                <span className="text-[14px] font-bold text-white leading-tight drop-shadow-lg">
                  {item.title}
                </span>
              </div>
            </div>
          </div>
        ))}
      </div>
    </section>

    {/* ====== Фильмы в топе ====== */}
    <section className="px-[56px] mb-[40px]">
      <h2 className="text-[20px] font-bold text-white mb-[16px] cursor-pointer hover:text-[#7b2fbf] transition-colors inline-block">
        Фильмы в топе
      </h2>
      <div className="flex gap-[10px] overflow-x-auto no-scrollbar">
        {FILMS.map((item) => (
          <div
            key={item.title}
            className="flex-shrink-0 w-[calc((100%-50px)/6)] min-w-[160px] group cursor-pointer"
          >
            <div className="relative aspect-[2/3] rounded-[8px] overflow-hidden mb-[8px]">
              <img
                src={item.image}
                alt={item.title}
                className="w-full h-full object-cover group-hover:scale-[1.03] transition-transform duration-300"
              />
            </div>
            <span className="text-[13px] text-white">{item.title}</span>
          </div>
        ))}
      </div>
    </section>
  </div>
);

export default OkkoMain;

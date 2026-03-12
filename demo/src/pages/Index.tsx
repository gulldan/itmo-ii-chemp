import * as React from "react";
import { useState } from "react";
import OkkoHeader from "@/components/OkkoHeader";
import OkkoMain from "@/components/OkkoMain";
import OkkoAISearch from "@/components/OkkoAISearch";

const Index = () => {
  const [activeTab, setActiveTab] = useState("Главная");

  return (
    <div className="min-h-screen bg-background">
      <OkkoHeader activeTab={activeTab} onTabChange={setActiveTab} />
      {activeTab === "AI Поиск" ? <OkkoAISearch /> : <OkkoMain />}
    </div>
  );
};

export default Index;

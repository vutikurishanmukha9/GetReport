import "@/styles/home.css";
import { Footer } from "@/components/Footer";
import { HeroSection } from "@/components/HeroSection";
import { HomeCapabilities } from "@/components/home/HomeCapabilities";
import { HomeHeader } from "@/components/home/HomeHeader";
import { HomeIntro } from "@/components/home/HomeIntro";
import { HomeTrustConversion } from "@/components/home/HomeTrustConversion";
import { HomeWorkflow } from "@/components/home/HomeWorkflow";

export default function Index() {
  return (
    <div className="home-page flex min-h-screen flex-col">
      <HomeHeader />
      <main id="main-content" tabIndex={-1} className="flex-1 focus:outline-none">
        <HeroSection />
        <HomeIntro />
        <HomeCapabilities />
        <HomeWorkflow />
        <HomeTrustConversion />
      </main>
      <Footer />
    </div>
  );
}

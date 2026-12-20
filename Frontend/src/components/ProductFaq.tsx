import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from "@/components/ui/accordion";

interface ProductFaqProps {
  id: string;
  questions: ReadonlyArray<{ question: string; answer: string }>;
}

export function ProductFaq({ id, questions }: ProductFaqProps) {
  return (
    <section id={id} aria-labelledby={`${id}-title`} className="site-container product-section product-split">
      <h2 id={`${id}-title`} className="section-title">Frequently asked questions</h2>
      <Accordion type="single" collapsible defaultValue={questions[0]?.question} className="product-faq">
        {questions.map(({ question, answer }) => (
          <AccordionItem key={question} value={question}>
            <AccordionTrigger className="gap-4 text-left text-sm font-semibold sm:text-base">{question}</AccordionTrigger>
            <AccordionContent className="max-w-prose text-muted-foreground">{answer}</AccordionContent>
          </AccordionItem>
        ))}
      </Accordion>
    </section>
  );
}

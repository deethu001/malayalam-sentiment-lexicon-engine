import argparse   #used to accept inputs from the command line
import sys   #it is used at the end to control the program's exit status
from pathlib import Path

from src.ingestion import ingest_data,IngestionError
from src.analyzer import MalayalamSentimentEngine
from src.visualizer import(
    plot_top_tokens,plot_violin_and_confusion,plot_correlation_heatmap,write_dashboard
)

def main()-> int:
    parser = argparse.ArgumentParser(description="Malayalam Sentiment Lexicon Pipeline")
    parser.add_argument("--input",required=True, help="Path to raw CSV")
    parser.add_argument("--output-dir", default ="data/processed", help="Directory for clean data")
    parser.add_argument("--report-dir",default="reports",help="Directory for figure and dashboard")
    args= parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    report_dir = Path(args.report_dir)

    clean_csv_path = output_dir/"clean_malayalam_sentiment.csv"
    audit_log_path = output_dir/"sentiment_ingestion_audit.log"
    figures_dir = report_dir/"figures"
    dashboard_path = report_dir/ "interactive_dashboard.html"

    if not input_path.exists():
        print(f"Error: input file {input_path} does not exist")
        return 1

    output_dir.mkdir(parents=True, exist_ok = True)
    figures_dir.mkdir(parents=True,exist_ok=True)

    # Step1: ingestion

    print("\n [1/4] Starting Ingestion Pipeline")
    try:
        stats = ingest_data(str(input_path),str(clean_csv_path),str(audit_log_path))
        print(f"  ->Valid rows: {stats['valid']}    |    Rejected: {stats['rejected']}")

        if stats.get('reasons'):
            print("  -> Rejection breakdown: ")
            for reason,count in stats['reasons'].items():
                print(f"            *{reason}: {count}")

    except IngestionError as e:
        print(f"        ->Ingestion error: {e}")
        return 1

    #step2:  analysis
    print("\n [2/4] Building lexicon and running analytics")

    try:
        engine = MalayalamSentimentEngine()
        engine.load_from_csv(str(clean_csv_path))

        engine.build_lexicon(min_df=5, laplace_alpha=1.0)

        engine.predict()
        engine.verify_log_odds()
        report=engine.summary_report()

        print(f"    ->Summary report: {report}")
        print(f"    ->Running statistical analytics")
        pos_set, neg_set, overlap = engine.extreme_tokens(cut=2.0)
        print(f"    ->Q5 Extreme tokens: {len(pos_set)} positive, {len(neg_set)} negative")
        beta, r2 = engine.ols_length_vs_strength()
        print(f"     ->Q6 OLS Regression R2: {r2:.4f}")

        by_domain, label_share,cross , pivot = engine.domain_tables()
        print("     ->Q7/Q8 Domain analytics generated")

        top_tokens= engine.top_tokens_long(k=5)
        print("    ->Q9 Top token per sentiment class generated")

    except Exception as e:
        print(f"    ->Analysis error: {e}")
        return 1

    #step3 and 4: visualization and dashboard

    success= True
    print("\n [3/4] Generating Visualizations")

    try:
        plot_top_tokens(engine.lexicon,str(figures_dir / "top_positive_negative_tokens.png"))
        plot_violin_and_confusion(engine.df,str(figures_dir/"distribution_regimes.png"))
        plot_correlation_heatmap(engine.df, str(figures_dir/"correlation_heatmap.png"))

        print("    ->Saved primary_envelope.png")
        print("    ->Saved distribution_regimes.png")
        print("    ->Saved correlation_heatmap.png")
    except Exception as e:
        print(f"    ->Visualization Error: {e}")

        success = False

    print("\n [4/4] Generating interactive plotly dashboard")
    try:
        write_dashboard(engine.lexicon,str(dashboard_path))
        print(f"   ->Saved dashboard to {dashboard_path}")
    except Exception as e:
        print(f"   ->Dashboard Error: {e}")
        success = False


    if not success:
        print("\n Pipeline failed to generate all required artifacts.Exit code 1.")
        return 1

    print("\nPipeline complete! Exit code 0")
    return 0

if __name__ == "__main__":
    sys.exit(main())
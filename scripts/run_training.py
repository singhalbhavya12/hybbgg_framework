"""
Training pipeline for NMSSM HY -> bbγγ analysis (Run 3).
Supports running specific eras, background processes, and analysis steps.
"""
import sys
import argparse
from pathlib import Path
import logging

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import (
    PARQUET_PATHS, OUTPUT_DIR, FEATURE_COLUMNS, RANDOM_STATE, BDT_PARAMS,
    AVAILABLE_ERAS, BACKGROUND_PROCESSES
)
from src.config.physics_info import BACKGROUNDS
from src.training.data_loader_multi_year import MultiYearDataLoader
from src.training.bdt_trainer import BDTTrainer
from src.training.inference import Inferencer
from src.utils.root_writer import ROOTWriter

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_parser():
    """Create command-line argument parser."""
    parser = argparse.ArgumentParser(
        description='NMSSM HY->bbγγ ML Analysis Framework — Run 3',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train on all eras with all backgrounds
  python run_training.py --train --eras all --bkg all

  # Train only on 2022 postEE with specific backgrounds
  python run_training.py --train --eras 2022_postEE --bkg ggF VBF ttH

  # Run complete pipeline for 2022+2023
  python run_training.py --full --eras 2022_preEE 2022_postEE 2023_preBPix 2023_postBPix

  # Only inference on data
  python run_training.py --inference --eras 2022_preEE 2022_postEE --model model.pkl

  # Check available parquet files
  python run_training.py --check-paths
        """
    )
    
    # Main pipeline options
    parser.add_argument('--train', action='store_true',
                       help='Train classifier model')
    parser.add_argument('--inference', action='store_true',
                       help='Apply trained model to data')
    parser.add_argument('--full', action='store_true',
                       help='Run complete pipeline (train + inference)')
    parser.add_argument('--check-paths', action='store_true',
                       help='Verify parquet file accessibility')
    
    # Era options
    parser.add_argument('--eras', nargs='+', default=['all'],
                       choices=AVAILABLE_ERAS + ['all'],
                       help='Era(s) to process (default: all)')
    # Keep --data as alias for backward compatibility
    parser.add_argument('--data', nargs='+', default=None,
                       help=argparse.SUPPRESS)
    
    # Background process options
    parser.add_argument('--bkg', nargs='+', default=['all'],
                       help='Background processes to include (default: all available)')
    
    # Model options
    parser.add_argument('--model', type=str, default=None,
                       help='Path to trained model (for inference)')
    parser.add_argument('--save-model', type=str, default='bdt_model.pkl',
                       help='Path to save trained model')
    
    # BDT hyperparameters
    parser.add_argument('--n-estimators', type=int, default=BDT_PARAMS['n_estimators'],
                       help='Number of boosting stages')
    parser.add_argument('--max-depth', type=int, default=BDT_PARAMS['max_depth'],
                       help='Maximum tree depth')
    parser.add_argument('--learning-rate', type=float, default=BDT_PARAMS['learning_rate'],
                       help='Learning rate')
    
    # Physics options
    parser.add_argument('--apply-physics-weights', action='store_true', default=True,
                       help='Apply cross-section and luminosity weights')
    parser.add_argument('--no-physics-weights', dest='apply_physics_weights', 
                       action='store_false',
                       help='Disable physics weighting')
    
    # Output options
    parser.add_argument('--output-dir', type=str, default=str(OUTPUT_DIR),
                       help='Output directory for results')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')
    
    return parser


def main():
    """Run analysis pipeline."""
    parser = create_parser()
    args = parser.parse_args()
    
    # Validate arguments
    if not any([args.train, args.inference, args.full, args.check_paths]):
        parser.print_help()
        return
    
    # Setup logging
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Process era arguments (support --data as alias for --eras)
    era_input = args.data if args.data is not None else args.eras
    if 'all' in era_input:
        eras = AVAILABLE_ERAS
    else:
        eras = era_input
    
    # Process background arguments
    if 'all' in args.bkg:
        bkg_processes = None  # Will use all available
    else:
        bkg_processes = args.bkg
    
    print("\n" + "="*70)
    print("NMSSM HY->bbγγ ML ANALYSIS — RUN 3")
    print("="*70)
    print(f"Eras: {eras}")
    print(f"Background processes: {bkg_processes if bkg_processes else 'all available'}")
    print(f"Physics weights: {args.apply_physics_weights}")
    print("="*70)
    
    # Initialize loader
    loader = MultiYearDataLoader(PARQUET_PATHS, random_state=RANDOM_STATE)
    
    # ============================================================
    # CHECK PATHS
    # ============================================================
    if args.check_paths or args.full or args.train or args.inference:
        print("\nVerifying parquet file access...")
        status = loader.verify_paths()
        
        all_ok = all(status.values())
        if not all_ok:
            print("\n✗ Some files not accessible. Update src/config/parquet_paths.py")
            if not args.train and not args.full:
                return
    
    # ============================================================
    # TRAINING
    # ============================================================
    if args.train or args.full:
        print("\n" + "="*70)
        print("LOADING & TRAINING")
        print("="*70)
        
        # Load MC
        mc_df = loader.combine_years_mc(
            years=eras,
            feature_columns=FEATURE_COLUMNS,
            apply_physics_weights=args.apply_physics_weights,
            add_engineered_features=True,
            background_processes=bkg_processes
        )
        
        if len(mc_df) == 0:
            print("✗ No MC data loaded. Check paths and configuration.")
            return
        
        print(f"\nTotal MC events: {len(mc_df)}")
        print(f"Signal: {(mc_df['label']==1).sum()}")
        print(f"Background: {(mc_df['label']==0).sum()}")
        print(f"Processes: {mc_df['process'].unique()}")
        
        # Prepare training data
        data_splits = loader.prepare_training_data(
            mc_df,
            feature_columns=FEATURE_COLUMNS,
            test_size=0.2,
            val_size=0.1,
            normalize_weights='balanced',
            stratify_by_year=True
        )
        
        # Train model
        trainer = BDTTrainer(random_state=RANDOM_STATE)
        bdt_params = {
            'n_estimators': args.n_estimators,
            'max_depth': args.max_depth,
            'learning_rate': args.learning_rate,
            'subsample': BDT_PARAMS['subsample'],
        }
        
        metrics = trainer.train(
            train_data=data_splits['train'],
            val_data=data_splits['val'],
            **bdt_params
        )
        
        # Save model
        model_path = Path(args.output_dir) / args.save_model
        model_path.parent.mkdir(parents=True, exist_ok=True)
        trainer.save(str(model_path))
        print(f"\n✓ Model saved: {model_path}")
        
        args.model = str(model_path)  # Use for inference
    
    # ============================================================
    # INFERENCE
    # ============================================================
    if args.inference or args.full:
        print("\n" + "="*70)
        print("INFERENCE ON DATA")
        print("="*70)
        
        if args.model is None:
            print("✗ No model specified. Use --model or --train first.")
            return
        
        inferencer = Inferencer(args.model)
        
        for era in eras:
            print(f"\nProcessing data for {era}...")
            
            data_df = loader.load_data_year(
                era, FEATURE_COLUMNS,
                add_engineered_features=True
            )
            
            if len(data_df) == 0:
                print(f"  No data for {era}")
                continue
            
            data_df['classifier_score'] = inferencer.apply_classifier(
                data_df, FEATURE_COLUMNS
            )
            
            # Write output
            output_path = Path(args.output_dir) / f'output_{era}.root'
            ROOTWriter.write_dataframe(
                data_df, str(output_path),
                columns=FEATURE_COLUMNS + ['label', 'weight', 'classifier_score', 'year', 'process']
            )
            
            print(f"  ✓ Processed {len(data_df)} events")
    
    print("\n" + "="*70)
    print("✓ ANALYSIS COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()
"""
Setup and Installation Helper for AI Driver Safety System
Run this script to install dependencies and configure the system
"""

import os
import sys
import subprocess
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SystemSetup:
    """Helper class for system setup"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent.absolute()
        self.models_dir = self.project_root / "models"
        self.data_dir = self.project_root / "data"
        self.outputs_dir = self.project_root / "outputs"
    
    def check_python_version(self):
        """Check Python version"""
        logger.info("Checking Python version...")
        
        if sys.version_info < (3, 8):
            logger.error("Python 3.8+ required")
            return False
        
        logger.info(f"Python {sys.version} ✓")
        return True
    
    def create_directories(self):
        """Create necessary directories"""
        logger.info("Creating directories...")
        
        dirs = [
            self.models_dir,
            self.data_dir / "logs",
            self.data_dir / "screenshots",
            self.data_dir / "recordings",
            self.outputs_dir / "screenshots",
            self.outputs_dir / "reports",
            self.outputs_dir / "graphs",
            self.project_root / "static" / "css",
            self.project_root / "static" / "js",
            self.project_root / "static" / "images",
            self.project_root / "templates"
        ]
        
        for dir_path in dirs:
            dir_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"  {dir_path.relative_to(self.project_root)} ✓")
        
        return True
    
    def install_requirements(self):
        """Install Python requirements"""
        logger.info("Installing Python requirements...")
        logger.info("This may take several minutes...")
        
        requirements_file = self.project_root / "requirements.txt"
        
        if not requirements_file.exists():
            logger.error(f"requirements.txt not found at {requirements_file}")
            return False
        
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-r", str(requirements_file)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            logger.info("Requirements installed ✓")
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to install requirements: {e}")
            return False
    
    def download_models(self):
        """Guide for downloading required models"""
        logger.info("Model files required...")
        
        models_needed = {
            "shape_predictor_68_face_landmarks.dat": {
                "url": "https://github.com/davisking/dlib-models/raw/master/shape_predictor_68_face_landmarks.dat.bz2",
                "size": "~99 MB (compressed)",
                "instructions": "Download, extract .bz2, place in models/ directory"
            },
            "yolov8n.pt": {
                "url": "Ultralytics will download automatically on first use",
                "size": "~6 MB",
                "instructions": "Will be downloaded to ~/.cache/torch when running"
            }
        }
        
        logger.info("\nRequired Models:")
        for model_name, model_info in models_needed.items():
            path = self.models_dir / model_name
            status = "✓" if path.exists() else "⚠️ MISSING"
            
            logger.info(f"\n{status} {model_name}")
            logger.info(f"   URL: {model_info['url']}")
            logger.info(f"   Size: {model_info['size']}")
            logger.info(f"   Instructions: {model_info['instructions']}")
        
        return True
    
    def create_dummy_files(self):
        """Create dummy audio files"""
        logger.info("Setting up audio files...")
        
        sounds_dir = self.project_root / "sounds"
        sounds_dir.mkdir(exist_ok=True)
        
        # Create placeholder files
        for sound_file in ["alarm.wav", "warning.wav"]:
            sound_path = sounds_dir / sound_file
            if not sound_path.exists():
                logger.info(f"  Creating placeholder: {sound_file}")
                # Create empty file (will use system beep if not present)
                sound_path.touch()
        
        return True
    
    def check_camera(self):
        """Check if camera is accessible"""
        logger.info("Checking camera access...")
        
        try:
            import cv2
            cap = cv2.VideoCapture(0)
            
            if cap.isOpened():
                logger.info("Camera detected ✓")
                cap.release()
                return True
            else:
                logger.warning("Camera not detected or not accessible")
                return False
        except Exception as e:
            logger.error(f"Error checking camera: {e}")
            return False
    
    def print_next_steps(self):
        """Print next steps"""
        logger.info("\n" + "="*60)
        logger.info("SETUP COMPLETE!")
        logger.info("="*60)
        
        logger.info("\n📋 Next Steps:")
        logger.info("\n1. Download Models (if not already done):")
        logger.info("   - Download shape_predictor_68_face_landmarks.dat.bz2")
        logger.info("   - Extract and place in 'models/' directory")
        
        logger.info("\n2. (Optional) Create Audio Files:")
        logger.info("   - Place alarm.wav in 'sounds/' directory")
        logger.info("   - Place warning.wav in 'sounds/' directory")
        
        logger.info("\n3. Start the System:")
        logger.info("   python desktop_app.py")
        
        logger.info("\n4. Access Web Dashboard:")
        logger.info("   Open browser: http://localhost:5000")
        
        logger.info("\n5. Keyboard Controls:")
        logger.info("   Q - Quit application")
        logger.info("   S - Take screenshot")
        logger.info("   P - Pause/resume")
        
        logger.info("\n📚 Documentation: See README.md")
        logger.info("="*60 + "\n")
    
    def run_setup(self):
        """Run complete setup"""
        logger.info("="*60)
        logger.info("AI Driver Safety System - Setup")
        logger.info("="*60 + "\n")
        
        # Check Python version
        if not self.check_python_version():
            logger.error("Setup failed: Python version check")
            return False
        
        # Create directories
        if not self.create_directories():
            logger.error("Setup failed: Directory creation")
            return False
        
        # Install requirements
        if not self.install_requirements():
            logger.error("Setup failed: Requirements installation")
            logger.info("Try manually: pip install -r requirements.txt")
            return False
        
        # Download models info
        self.download_models()
        
        # Create dummy audio files
        self.create_dummy_files()
        
        # Check camera
        self.check_camera()
        
        # Print next steps
        self.print_next_steps()
        
        return True


def main():
    """Main setup entry point"""
    setup = SystemSetup()
    
    try:
        if setup.run_setup():
            logger.info("✓ Setup completed successfully!")
            return 0
        else:
            logger.error("✗ Setup failed!")
            return 1
    except Exception as e:
        logger.error(f"Setup error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())

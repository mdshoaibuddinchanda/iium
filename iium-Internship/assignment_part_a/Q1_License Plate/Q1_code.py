#!/usr/bin/env python3
"""
Malaysian License Plate Quality Analyzer

A compact, GitHub-friendly tool for analyzing Malaysian license plate quality
by comparing front and rear images to detect character damage and OCR issues.

Author: Enhanced version
License: MIT
"""

import cv2
import numpy as np
import os
import re
from pathlib import Path
from datetime import datetime
import argparse
import sys
from typing import Dict, List, Tuple, Optional

try:
    import easyocr
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    print("⚠️  EasyOCR not installed. Install with: pip install easyocr")


class LicensePlateAnalyzer:
    """Malaysian License Plate Quality Analyzer"""
    
    # Malaysian plate patterns
    PLATE_PATTERNS = [
        r'^[A-Z]{1,3}\d{1,4}[A-Z]?$',  # ABC1234, AB123A
        r'^\d{1,4}[A-Z]{1,3}$',        # 1234ABC
        r'^[A-Z]\d{1,4}[A-Z]{1,2}$',   # A1234BC
        r'^W[A-Z]{1,2}\d{1,4}[A-Z]?$', # Wilayah plates
    ]
    
    def __init__(self, use_gpu: bool = False, verbose: bool = True):
        """Initialize analyzer with optional GPU support"""
        self.verbose = verbose
        self.ocr_reader = None
        
        if OCR_AVAILABLE:
            try:
                self.ocr_reader = easyocr.Reader(['en'], gpu=use_gpu, verbose=False)
                if verbose:
                    print(f"✅ OCR initialized ({'GPU' if use_gpu else 'CPU'})")
            except Exception as e:
                if verbose:
                    print(f"⚠️  OCR initialization failed: {e}")
        
        if verbose:
            print("🇲🇾 Malaysian License Plate Analyzer Ready")
    
    def load_image_pairs(self, dataset_path: str) -> List[Dict]:
        """Load matching front/rear image pairs from dataset"""
        dataset_dir = Path(dataset_path).resolve()
        
        # Try multiple directory structures
        structures = [
            (dataset_dir / "data" / "front", dataset_dir / "data" / "rear"),
            (dataset_dir / "front", dataset_dir / "rear"),
            (Path.cwd() / "front", Path.cwd() / "rear"),
        ]
        
        front_dir = rear_dir = None
        for front, rear in structures:
            if front.exists() and rear.exists():
                front_dir, rear_dir = front, rear
                break
        
        if not front_dir or not rear_dir:
            print(f"❌ Front/rear directories not found in {dataset_dir}")
            return []
        
        # Match image pairs
        extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        front_images = {f.stem: f for f in front_dir.iterdir() 
                       if f.suffix.lower() in extensions}
        rear_images = {f.stem: f for f in rear_dir.iterdir() 
                      if f.suffix.lower() in extensions}
        
        pairs = [{'name': name, 'front': front_images[name], 'rear': rear_images[name]}
                for name in front_images if name in rear_images]
        
        print(f"📊 Found {len(pairs)} image pairs")
        return pairs
    
    def extract_text(self, image: np.ndarray) -> Tuple[str, float]:
        """Extract text from license plate using OCR"""
        if image is None or not self.ocr_reader:
            return "", 0.0
        
        try:
            # Try multiple preprocessing approaches
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Approach 1: CLAHE enhancement
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            
            # Approach 2: Simple thresholding
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Try OCR on both versions
            best_text, best_conf = "", 0.0
            all_candidates = []
            
            for processed_img in [enhanced, thresh, gray]:
                try:
                    results = self.ocr_reader.readtext(processed_img)
                    
                    for _, text, confidence in results:
                        clean_text = re.sub(r'[^A-Z0-9]', '', text.upper())
                        
                        # Filter out obvious non-plate text
                        if self._is_likely_plate_text(clean_text, confidence):
                            all_candidates.append((clean_text, confidence))
                                
                except Exception:
                    continue
            
            # Sort candidates by plate likelihood and confidence
            if all_candidates:
                # Prioritize Malaysian plate patterns
                plate_candidates = [(text, conf) for text, conf in all_candidates 
                                  if self._is_malaysian_plate(text)]
                
                if plate_candidates:
                    # Choose best Malaysian plate pattern
                    best_text, best_conf = max(plate_candidates, key=lambda x: x[1])
                else:
                    # Choose best general candidate
                    best_text, best_conf = max(all_candidates, key=lambda x: x[1])
            
            return best_text, best_conf
            
        except Exception:
            return "", 0.0
    
    def _is_likely_plate_text(self, text: str, confidence: float) -> bool:
        """Filter out obvious non-plate text like timestamps, addresses, etc."""
        if not text or len(text) < 3:
            return False
        
        # Filter out obvious non-plate patterns
        non_plate_patterns = [
            r'TIME\d+',           # Timestamps like TIME20250915141813953
            r'\d{8,}',            # Long numbers (8+ digits)
            r'ADDRESS',           # Address text
            r'DATE\d+',           # Date stamps
            r'IMG\d+',            # Image names
            r'DSC\d+',            # Camera file names
            r'[A-Z]{10,}',        # Very long letter sequences
            r'\d{4}[01]\d[0-3]\d', # Date patterns YYYYMMDD
        ]
        
        for pattern in non_plate_patterns:
            if re.search(pattern, text):
                return False
        
        # Must have reasonable length for a plate
        if len(text) > 10:
            return False
        
        # Must have both letters and numbers (typical for plates)
        has_letter = bool(re.search(r'[A-Z]', text))
        has_number = bool(re.search(r'\d', text))
        
        # Accept if it looks like a plate OR has very high confidence
        return (has_letter and has_number) or confidence > 0.95
    
    def _is_malaysian_plate(self, text: str) -> bool:
        """Check if text matches Malaysian plate patterns"""
        if not text or len(text) < 3:
            return False
            
        # Check specific Malaysian patterns first
        for pattern in self.PLATE_PATTERNS:
            if re.match(pattern, text):
                return True
        
        # General validation: must have both letters and numbers
        has_letter = bool(re.search(r'[A-Z]', text))
        has_number = bool(re.search(r'\d', text))
        valid_length = 3 <= len(text) <= 10
        
        return has_letter and has_number and valid_length
    
    def calculate_quality_metrics(self, image: np.ndarray) -> Dict[str, float]:
        """Calculate image quality metrics"""
        if image is None:
            return {'sharpness': 0, 'brightness': 0, 'contrast': 0, 'noise': 1}
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        return {
            'sharpness': float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            'brightness': float(np.mean(gray)),
            'contrast': float(np.std(gray)),
            'noise': float(np.std(cv2.filter2D(gray, -1, 
                          np.array([[-1,-1,-1], [-1,8,-1], [-1,-1,-1]]))) / 255)
        }
    
    def analyze_character_damage(self, image: np.ndarray, text: str, confidence: float) -> Dict:
        """Analyze character damage in license plate"""
        if image is None:
            return {
                'damaged': True, 'severity': 'SEVERE', 'readable_chars': 0,
                'description': 'Image unreadable', 'issues': ['Complete failure']
            }
        
        readable_chars = len(text) if text else 0
        expected_chars = 6
        issues = []
        
        # Initial damage assessment based on OCR results
        if readable_chars == 0:
            severity, damaged = 'SEVERE', True
            issues.append('NO CHARACTERS READABLE')
        elif readable_chars < 3:
            severity, damaged = 'SEVERE', True
            issues.append('MOST CHARACTERS DESTROYED')
        elif readable_chars < expected_chars:
            severity, damaged = 'MODERATE', True
            issues.append(f'MISSING {expected_chars - readable_chars} CHARACTERS')
        elif confidence < 0.5:
            severity, damaged = 'MILD', True
            issues.append('LOW CONFIDENCE READING')
        else:
            severity, damaged = 'NONE', False
            issues.append('Characters intact')
        
        # Additional quality checks that can upgrade damage severity
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        quality_issues = []
        
        # Check for blur (adjusted threshold)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        if sharpness < 100:  # Increased threshold for better detection
            quality_issues.append('BLUR DAMAGE')
        
        # Check for contrast (adjusted threshold)
        contrast = np.std(gray)
        if contrast < 30:  # Increased threshold
            quality_issues.append('CONTRAST DAMAGE')
        
        # Check brightness
        brightness = np.mean(gray)
        if brightness < 50:  # Slightly increased threshold
            quality_issues.append('TOO DARK')
        elif brightness > 200:  # Slightly decreased threshold
            quality_issues.append('OVEREXPOSED')
        
        # Update damage assessment based on quality issues
        if quality_issues:
            issues.extend(quality_issues)
            damaged = True
            
            # Upgrade severity if quality issues are severe
            if len(quality_issues) >= 2 or sharpness < 50 or contrast < 15:
                if severity == 'NONE':
                    severity = 'MODERATE'
                elif severity == 'MILD':
                    severity = 'MODERATE'
            elif severity == 'NONE':
                severity = 'MILD'
        
        # Final description
        if damaged:
            description = f"{severity} DAMAGE - {readable_chars}/{expected_chars} chars readable"
        else:
            description = f"NO DAMAGE - {readable_chars}/{expected_chars} chars readable"
        
        return {
            'damaged': damaged,
            'severity': severity,
            'readable_chars': readable_chars,
            'expected_chars': expected_chars,
            'description': description,
            'issues': issues,
            'confidence': confidence
        }
    
    def compare_pair(self, front_img: np.ndarray, rear_img: np.ndarray, name: str) -> Dict:
        """Compare front and rear license plate images"""
        # Extract text and analyze damage
        front_text, front_conf = self.extract_text(front_img)
        rear_text, rear_conf = self.extract_text(rear_img)
        
        front_damage = self.analyze_character_damage(front_img, front_text, front_conf)
        rear_damage = self.analyze_character_damage(rear_img, rear_text, rear_conf)
        
        # Calculate scores and determine better image
        front_score = self._calculate_score(front_conf, front_damage)
        rear_score = self._calculate_score(rear_conf, rear_damage)
        
        better = "front" if front_score > rear_score else "rear"
        if abs(front_score - rear_score) < 0.1:
            better = "similar"
        
        # Determine the most reliable reading and recommendation
        recommendation = self._determine_recommendation(front_text, rear_text, front_conf, rear_conf, 
                                                      front_damage, rear_damage, front_score, rear_score)
        
        # Determine issues and verdict
        issues = []
        if front_damage['damaged']:
            issues.append(f"FRONT: {front_damage['description']}")
        if rear_damage['damaged']:
            issues.append(f"REAR: {rear_damage['description']}")
        
        text_match = front_text == rear_text if front_text and rear_text else False
        if not text_match and front_text and rear_text:
            issues.append(f"TEXT MISMATCH: '{front_text}' vs '{rear_text}'")
        
        # Final verdict
        if front_damage['damaged'] and rear_damage['damaged']:
            verdict = "BOTH PLATES DAMAGED"
        elif front_damage['damaged']:
            verdict = "FRONT PLATE DAMAGED"
        elif rear_damage['damaged']:
            verdict = "REAR PLATE DAMAGED"
        else:
            verdict = "NO DAMAGE DETECTED"
        
        return {
            'name': name,
            'front_text': front_text,
            'rear_text': rear_text,
            'front_confidence': front_conf,
            'rear_confidence': rear_conf,
            'text_match': text_match,
            'front_damage': front_damage,
            'rear_damage': rear_damage,
            'better_image': better,
            'issues': issues,
            'verdict': verdict,
            'has_damage': front_damage['damaged'] or rear_damage['damaged'],
            'recommendation': recommendation
        }
    
    def _calculate_score(self, confidence: float, damage: Dict) -> float:
        """Calculate overall quality score"""
        char_ratio = damage['readable_chars'] / max(damage['expected_chars'], 1)
        severity_penalty = {'SEVERE': 0.8, 'MODERATE': 0.5, 'MILD': 0.2, 'NONE': 0.0}
        penalty = severity_penalty.get(damage['severity'], 0.0)
        
        base_score = (confidence * 0.5) + (char_ratio * 0.3) + ((1 - penalty) * 0.2)
        
        # Heavily penalize obviously wrong readings (like timestamps)
        if damage['readable_chars'] > 10:  # Too long for a plate
            base_score *= 0.1
        
        return base_score
    
    def _determine_recommendation(self, front_text: str, rear_text: str, 
                                front_conf: float, rear_conf: float,
                                front_damage: Dict, rear_damage: Dict,
                                front_score: float, rear_score: float) -> Dict:
        """Determine which plate reading is more reliable and provide recommendation"""
        
        # Initialize recommendation structure
        recommendation = {
            'trusted_reading': '',
            'trusted_source': '',
            'confidence_level': '',
            'reason': '',
            'alternative_reading': '',
            'reliability_score': 0.0
        }
        
        # Check for obvious misreadings (timestamps, etc.)
        front_is_valid_plate = self._is_malaysian_plate(front_text) if front_text else False
        rear_is_valid_plate = self._is_malaysian_plate(rear_text) if rear_text else False
        
        # Case 1: One reading is clearly invalid (like timestamp), trust the valid one
        if front_text and rear_text:
            if rear_is_valid_plate and not front_is_valid_plate:
                recommendation.update({
                    'trusted_reading': rear_text,
                    'trusted_source': 'REAR',
                    'confidence_level': self._get_confidence_level(rear_conf),
                    'reason': f'Front reading "{front_text}" appears to be metadata/timestamp, rear shows valid plate format',
                    'alternative_reading': front_text,
                    'reliability_score': rear_score
                })
                return recommendation
            elif front_is_valid_plate and not rear_is_valid_plate:
                recommendation.update({
                    'trusted_reading': front_text,
                    'trusted_source': 'FRONT',
                    'confidence_level': self._get_confidence_level(front_conf),
                    'reason': f'Rear reading "{rear_text}" appears to be metadata/timestamp, front shows valid plate format',
                    'alternative_reading': rear_text,
                    'reliability_score': front_score
                })
                return recommendation
        
        # Case 2: Both plates are severely damaged
        if front_damage['severity'] == 'SEVERE' and rear_damage['severity'] == 'SEVERE':
            recommendation.update({
                'trusted_reading': 'UNREADABLE',
                'trusted_source': 'NONE',
                'confidence_level': 'NO CONFIDENCE',
                'reason': 'Both front and rear plates are severely damaged',
                'alternative_reading': 'N/A',
                'reliability_score': 0.0
            })
            return recommendation
        
        # Case 3: One plate is severely damaged, trust the other
        if front_damage['severity'] == 'SEVERE' and rear_damage['severity'] != 'SEVERE':
            recommendation.update({
                'trusted_reading': rear_text or 'PARTIAL',
                'trusted_source': 'REAR',
                'confidence_level': self._get_confidence_level(rear_conf),
                'reason': f'Front plate severely damaged, rear plate has {rear_damage["readable_chars"]} readable characters',
                'alternative_reading': front_text or 'UNREADABLE',
                'reliability_score': rear_score
            })
            return recommendation
            
        if rear_damage['severity'] == 'SEVERE' and front_damage['severity'] != 'SEVERE':
            recommendation.update({
                'trusted_reading': front_text or 'PARTIAL',
                'trusted_source': 'FRONT',
                'confidence_level': self._get_confidence_level(front_conf),
                'reason': f'Rear plate severely damaged, front plate has {front_damage["readable_chars"]} readable characters',
                'alternative_reading': rear_text or 'UNREADABLE',
                'reliability_score': front_score
            })
            return recommendation
        
        # Case 4: Both plates readable, check for consistency
        if front_text and rear_text:
            if front_text == rear_text:
                # Perfect match - trust the higher confidence one
                if front_conf >= rear_conf:
                    recommendation.update({
                        'trusted_reading': front_text,
                        'trusted_source': 'FRONT (CONFIRMED BY REAR)',
                        'confidence_level': 'HIGH CONFIDENCE',
                        'reason': f'Both plates show identical text "{front_text}", front has higher OCR confidence',
                        'alternative_reading': rear_text,
                        'reliability_score': max(front_score, rear_score)
                    })
                else:
                    recommendation.update({
                        'trusted_reading': rear_text,
                        'trusted_source': 'REAR (CONFIRMED BY FRONT)',
                        'confidence_level': 'HIGH CONFIDENCE',
                        'reason': f'Both plates show identical text "{rear_text}", rear has higher OCR confidence',
                        'alternative_reading': front_text,
                        'reliability_score': max(front_score, rear_score)
                    })
            else:
                # Mismatch - prefer valid plate format, then higher score
                if rear_is_valid_plate and not front_is_valid_plate:
                    recommendation.update({
                        'trusted_reading': rear_text,
                        'trusted_source': 'REAR',
                        'confidence_level': self._get_confidence_level(rear_conf),
                        'reason': f'Text mismatch: rear shows valid plate format "{rear_text}", front shows "{front_text}"',
                        'alternative_reading': front_text,
                        'reliability_score': rear_score
                    })
                elif front_is_valid_plate and not rear_is_valid_plate:
                    recommendation.update({
                        'trusted_reading': front_text,
                        'trusted_source': 'FRONT',
                        'confidence_level': self._get_confidence_level(front_conf),
                        'reason': f'Text mismatch: front shows valid plate format "{front_text}", rear shows "{rear_text}"',
                        'alternative_reading': rear_text,
                        'reliability_score': front_score
                    })
                elif front_score > rear_score:
                    recommendation.update({
                        'trusted_reading': front_text,
                        'trusted_source': 'FRONT',
                        'confidence_level': self._get_confidence_level(front_conf),
                        'reason': f'Text mismatch detected. Front plate has better quality score ({front_score:.2f} vs {rear_score:.2f})',
                        'alternative_reading': rear_text,
                        'reliability_score': front_score
                    })
                else:
                    recommendation.update({
                        'trusted_reading': rear_text,
                        'trusted_source': 'REAR',
                        'confidence_level': self._get_confidence_level(rear_conf),
                        'reason': f'Text mismatch detected. Rear plate has better quality score ({rear_score:.2f} vs {front_score:.2f})',
                        'alternative_reading': front_text,
                        'reliability_score': rear_score
                    })
        
        # Case 5: Only one plate has readable text
        elif front_text and not rear_text:
            recommendation.update({
                'trusted_reading': front_text,
                'trusted_source': 'FRONT',
                'confidence_level': self._get_confidence_level(front_conf),
                'reason': 'Only front plate has readable text',
                'alternative_reading': 'UNREADABLE',
                'reliability_score': front_score
            })
        elif rear_text and not front_text:
            recommendation.update({
                'trusted_reading': rear_text,
                'trusted_source': 'REAR',
                'confidence_level': self._get_confidence_level(rear_conf),
                'reason': 'Only rear plate has readable text',
                'alternative_reading': 'UNREADABLE',
                'reliability_score': rear_score
            })
        
        # Case 6: Neither plate has readable text
        else:
            recommendation.update({
                'trusted_reading': 'UNREADABLE',
                'trusted_source': 'NONE',
                'confidence_level': 'NO CONFIDENCE',
                'reason': 'Neither front nor rear plate has readable text',
                'alternative_reading': 'N/A',
                'reliability_score': 0.0
            })
        
        return recommendation
    
    def _get_confidence_level(self, confidence: float) -> str:
        """Convert confidence score to human-readable level"""
        if confidence >= 0.8:
            return 'HIGH CONFIDENCE'
        elif confidence >= 0.6:
            return 'MEDIUM CONFIDENCE'
        elif confidence >= 0.4:
            return 'LOW CONFIDENCE'
        else:
            return 'VERY LOW CONFIDENCE'
    
    def process_dataset(self, dataset_path: str, output_path: str = "result") -> List[Dict]:
        """Process entire dataset and generate report"""
        print(f"📁 Processing: {Path(dataset_path).resolve()}")

        pairs = self.load_image_pairs(dataset_path)
        if not pairs:
            print("❌ No image pairs found")
            return []

        results = []
        for pair in pairs:
            front_img = cv2.imread(str(pair['front']))
            rear_img = cv2.imread(str(pair['rear']))

            if front_img is None or rear_img is None:
                print(f"⚠️  Failed to load: {pair['name']}")
                continue

            result = self.compare_pair(front_img, rear_img, pair['name'])
            results.append(result)

            if self.verbose:
                status = "❌ DAMAGED" if result['has_damage'] else "✅ OK"
                rec = result['recommendation']
                trusted_info = f"→ Trust: {rec['trusted_source']} ('{rec['trusted_reading']}')"
                print(f"  {result['name']}: {status} {trusted_info}")

        # Save results
        self._generate_report(results, output_path)
        print(f"✅ Analysis complete! Results saved in: {Path(output_path).resolve()}")
        return results


    def _generate_report(self, results: List[Dict], output_path: str):
        """Generate comprehensive analysis report"""
        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        report_file = output_dir / "result.txt"

        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("🇲🇾 MALAYSIAN LICENSE PLATE ANALYSIS REPORT\n")
            f.write("=" * 60 + "\n\n")

            if not results:
                f.write("No results to analyze.\n")
                return

            # Summary
            total = len(results)
            damaged = sum(1 for r in results if r['has_damage'])
            text_matches = sum(1 for r in results if r['text_match'])
            
            # Recommendation statistics
            front_trusted = sum(1 for r in results if 'FRONT' in r['recommendation']['trusted_source'])
            rear_trusted = sum(1 for r in results if 'REAR' in r['recommendation']['trusted_source'])
            unreadable = sum(1 for r in results if r['recommendation']['trusted_reading'] == 'UNREADABLE')
            high_confidence = sum(1 for r in results if 'HIGH CONFIDENCE' in r['recommendation']['confidence_level'])

            f.write("📊 SUMMARY\n")
            f.write(f"Total pairs analyzed: {total}\n")
            f.write(f"Pairs with damage: {damaged} ({damaged/total*100:.1f}%)\n")
            f.write(f"Text matches: {text_matches} ({text_matches/total*100:.1f}%)\n")
            f.write(f"Front plate trusted: {front_trusted} ({front_trusted/total*100:.1f}%)\n")
            f.write(f"Rear plate trusted: {rear_trusted} ({rear_trusted/total*100:.1f}%)\n")
            f.write(f"Unreadable plates: {unreadable} ({unreadable/total*100:.1f}%)\n")
            f.write(f"High confidence readings: {high_confidence} ({high_confidence/total*100:.1f}%)\n\n")

            # Detailed section
            f.write("📋 DETAILED ANALYSIS\n")
            f.write("-" * 40 + "\n\n")

            for i, result in enumerate(results, 1):
                f.write(f"{i}. {result['name']}\n")
                f.write(f"   Verdict: {result['verdict']}\n")
                f.write(f"   Front: '{result['front_text']}' ({result['front_confidence']:.1%})\n")
                f.write(f"   Rear:  '{result['rear_text']}' ({result['rear_confidence']:.1%})\n")
                f.write(f"   Match: {'✅' if result['text_match'] else '❌'}\n")
                
                # Add recommendation section
                rec = result['recommendation']
                f.write(f"\n   🎯 RECOMMENDATION:\n")
                f.write(f"   ✅ Trusted Reading: '{rec['trusted_reading']}'\n")
                f.write(f"   📍 Source: {rec['trusted_source']}\n")
                f.write(f"   🔒 Confidence: {rec['confidence_level']}\n")
                f.write(f"   💡 Reason: {rec['reason']}\n")
                if rec['alternative_reading'] != 'N/A':
                    f.write(f"   ⚠️  Alternative: '{rec['alternative_reading']}'\n")
                f.write(f"   📊 Reliability Score: {rec['reliability_score']:.2f}\n")

                if result['issues']:
                    f.write(f"\n   ⚠️  Issues: {'; '.join(result['issues'])}\n")

                f.write("\n" + "─" * 50 + "\n")

            f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Malaysian License Plate Quality Analyzer")
    parser.add_argument("--dataset", "-d", required=True, help="Path to dataset directory")
    parser.add_argument("--output", "-o", default=None, help="Output directory")
    parser.add_argument("--gpu", action="store_true", help="Use GPU for OCR (requires CUDA)")
    parser.add_argument("--quiet", "-q", action="store_true", help="Suppress verbose output")
    
    args = parser.parse_args()
    
    # Check requirements
    if not OCR_AVAILABLE:
        print("❌ EasyOCR not available. Install with: pip install easyocr")
        sys.exit(1)
    
    # Set default output directory relative to the script location
    if args.output is None:
        script_dir = Path(__file__).parent
        args.output = script_dir / "results"
    
    # Initialize and run analyzer
    analyzer = LicensePlateAnalyzer(use_gpu=args.gpu, verbose=not args.quiet)
    results = analyzer.process_dataset(args.dataset, args.output)
    
    # Print summary
    if results:
        damaged_count = sum(1 for r in results if r['has_damage'])
        print(f"\n📈 SUMMARY: {damaged_count}/{len(results)} pairs have damage")
    else:
        print("❌ No results generated")


if __name__ == "__main__":
    main()
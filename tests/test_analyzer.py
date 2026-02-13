import pytest
from src.analyzer.dataset_stats import compute_dataset_stats
from src.analyzer.class_distribution import analyze_class_distribution

def test_compute_dataset_stats():
    # Mock dataset
    dataset = {
        'class_a': ['img1.jpg', 'img2.jpg'],
        'class_b': ['img3.jpg'],
        'class_c': ['img4.jpg', 'img5.jpg', 'img6.jpg']
    }
    
    stats = compute_dataset_stats(dataset)
    
    assert stats['total_images'] == 6
    assert stats['class_counts']['class_a'] == 2
    assert stats['class_counts']['class_b'] == 1
    assert stats['class_counts']['class_c'] == 3

def test_analyze_class_distribution():
    # Mock dataset
    dataset = {
        'class_a': ['img1.jpg', 'img2.jpg'],
        'class_b': ['img3.jpg'],
        'class_c': ['img4.jpg', 'img5.jpg', 'img6.jpg']
    }
    
    distribution = analyze_class_distribution(dataset)
    
    assert distribution['class_a'] == 0.3333
    assert distribution['class_b'] == 0.1667
    assert distribution['class_c'] == 0.5
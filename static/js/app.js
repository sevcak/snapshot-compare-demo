document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('uploadForm');
    const baselineInput = document.getElementById('baseline');
    const currentInput = document.getElementById('current');
    const compareBtn = document.getElementById('compareBtn');
    const resultsDashboard = document.getElementById('results-dashboard');
    
    const mockSection = document.getElementById('mock-section');
    const toggleMockBtn = document.getElementById('toggleMockBtn');
    const mockForm = document.getElementById('mockForm');
    const mockInput = document.getElementById('mock-upload');
    const generateMockBtn = document.getElementById('generateMockBtn');
    const mockTypeSelect = document.getElementById('mockType');
    
    const infoSection = document.getElementById('pipeline-info');
    const toggleInfoBtn = document.getElementById('toggleInfoBtn');

    // Toggle Mock Section
    toggleMockBtn.addEventListener('click', () => {
        mockSection.classList.toggle('hidden');
        if (!mockSection.classList.contains('hidden')) {
            infoSection.classList.add('hidden'); // hide info if mock is opened
            mockSection.scrollIntoView({ behavior: 'smooth' });
        }
    });

    // Toggle Info Section
    if (toggleInfoBtn) {
        toggleInfoBtn.addEventListener('click', () => {
            infoSection.classList.toggle('hidden');
            if (!infoSection.classList.contains('hidden')) {
                mockSection.classList.add('hidden'); // hide mock if info is opened
                infoSection.scrollIntoView({ behavior: 'smooth' });
            }
        });
    }

    // Handle Drag and Drop and Previews
    function setupFileInput(inputId, dropZoneId, previewId) {
        const input = document.getElementById(inputId);
        const dropZone = document.getElementById(dropZoneId);
        const preview = document.getElementById(previewId);

        // Preview logic
        input.addEventListener('change', function() {
            if (this.files && this.files[0]) {
                const reader = new FileReader();
                reader.onload = function(e) {
                    preview.src = e.target.result;
                    dropZone.classList.add('has-file');
                }
                reader.readAsDataURL(this.files[0]);
                checkFormValidity();
            } else {
                dropZone.classList.remove('has-file');
                preview.src = '';
                checkFormValidity();
            }
        });

        // Drag & Drop effects
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, preventDefaults, false);
        });

        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }

        ['dragenter', 'dragover'].forEach(eventName => {
            dropZone.addEventListener(eventName, () => dropZone.classList.add('dragover'), false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, () => dropZone.classList.remove('dragover'), false);
        });

        dropZone.addEventListener('drop', function(e) {
            let dt = e.dataTransfer;
            let files = dt.files;
            input.files = files;
            // Manually trigger change event for preview
            const event = new Event('change');
            input.dispatchEvent(event);
        });
    }

    setupFileInput('baseline', 'drop-baseline', 'preview-baseline');
    setupFileInput('current', 'drop-current', 'preview-current');
    setupFileInput('mock-upload', 'drop-mock', 'preview-mock');

    function checkFormValidity() {
        if (baselineInput.files.length > 0 && currentInput.files.length > 0) {
            compareBtn.removeAttribute('disabled');
        } else {
            compareBtn.setAttribute('disabled', 'true');
        }
        
        if (mockInput.files.length > 0) {
            generateMockBtn.removeAttribute('disabled');
        } else {
            generateMockBtn.setAttribute('disabled', 'true');
        }
    }

    // Handle Form Submission
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        if (!baselineInput.files[0] || !currentInput.files[0]) return;

        // UI Loading state
        compareBtn.classList.add('loading');
        compareBtn.setAttribute('disabled', 'true');
        resultsDashboard.classList.add('hidden');

        const formData = new FormData();
        formData.append('baseline', baselineInput.files[0]);
        formData.append('current', currentInput.files[0]);
        formData.append('pm_threshold', document.getElementById('pmThreshold').value);
        formData.append('pm_allowed', document.getElementById('pmAllowed').value);
        formData.append('gmsm_threshold', document.getElementById('gmsmThreshold').value);
        formData.append('ssim_threshold', document.getElementById('ssimThreshold').value);
        formData.append('smoothing_radius', document.getElementById('smoothingRadius').value);
        formData.append('patch_size', document.getElementById('patchSize').value);
        formData.append('early_exit', document.getElementById('earlyExit').checked);

        try {
            const response = await fetch('/api/compare', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                throw new Error('Network response was not ok');
            }

            const data = await response.json();
            
            // Populate Results
            document.getElementById('res-baseline').src = data.baseline_image;
            document.getElementById('res-current').src = data.current_image;
            
            // Function to handle skipped phases
            const handlePhase = (phaseId, dataObj, scoreId, scoreProp, fixed) => {
                const card = document.getElementById(phaseId + '-card');
                if (!card) return;
                
                if (!dataObj) {
                    card.querySelector('img').src = '';
                    card.querySelector('img').alt = 'Phase Skipped (Early Exit)';
                    document.getElementById(scoreId).innerText = 'Skipped';
                    card.classList.add('skipped-card');
                } else {
                    card.querySelector('img').src = dataObj.diff_image;
                    card.querySelector('img').alt = phaseId + ' Diff';
                    let val = dataObj[scoreProp];
                    if (fixed !== undefined) val = val.toFixed(fixed);
                    else val = val.toLocaleString();
                    document.getElementById(scoreId).innerText = val;
                    card.classList.remove('skipped-card');
                }
            };
            
            // Pixelmatch
            document.getElementById('res-pixelmatch').src = data.pixelmatch.diff_image;
            document.getElementById('pixelmatch-score').innerText = data.pixelmatch.score.toLocaleString();
            
            handlePhase('hybrid', data.hybrid, 'hybrid-score', 'flat_diff_pixels', undefined);
            handlePhase('gmsm', data.gmsm, 'gmsm-score', 'score', 5);
            handlePhase('ssim', data.ssim, 'ssim-score', 'score', 5);
            
            // Verdicts Update function
            const updateVerdict = (id, passed, skipped) => {
                const el = document.getElementById(id);
                if (skipped) {
                    el.innerText = 'SKIPPED';
                    el.className = 'verdict-status verdict-skipped';
                } else {
                    el.innerText = passed ? 'PASS' : 'FAIL';
                    el.className = 'verdict-status ' + (passed ? 'verdict-pass' : 'verdict-fail');
                }
            };

            updateVerdict('verdict-pm', data.verdicts.pixelmatch_only, false);
            if (document.getElementById('verdict-hybrid')) {
                updateVerdict('verdict-hybrid', data.verdicts.hybrid_only, !data.hybrid);
            }
            updateVerdict('verdict-gmsm', data.verdicts.gmsm_only, !data.gmsm);
            updateVerdict('verdict-ssim', data.verdicts.ssim_only, !data.ssim);
            updateVerdict('verdict-combined', data.verdicts.combined, false);

            // Show Dashboard
            resultsDashboard.classList.remove('hidden');
            
            // Smooth scroll to results
            resultsDashboard.scrollIntoView({ behavior: 'smooth' });

        } catch (error) {
            console.error('Error:', error);
            alert('An error occurred during comparison. Please try again.');
        } finally {
            compareBtn.classList.remove('loading');
            compareBtn.removeAttribute('disabled');
        }
    });

    // Handle Mock Generation
    mockForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        if (!mockInput.files[0]) return;

        generateMockBtn.classList.add('loading');
        generateMockBtn.setAttribute('disabled', 'true');

        const formData = new FormData();
        formData.append('image', mockInput.files[0]);
        formData.append('mock_type', mockTypeSelect.value);

        try {
            const response = await fetch('/api/generate-mock', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                throw new Error('Network response was not ok');
            }

            const blob = await response.blob();
            const mockFile = new File([blob], "mocked_current.png", { type: "image/png" });

            // Automatically set Baseline and Current inputs
            // We use DataTransfer to programmatically set FileList on the inputs
            
            // Set baseline to the originally uploaded mock image
            const dtBase = new DataTransfer();
            dtBase.items.add(mockInput.files[0]);
            baselineInput.files = dtBase.files;
            
            // Set current to the generated mock image
            const dtCurr = new DataTransfer();
            dtCurr.items.add(mockFile);
            currentInput.files = dtCurr.files;

            // Trigger preview updates
            baselineInput.dispatchEvent(new Event('change'));
            currentInput.dispatchEvent(new Event('change'));

            // Automatically click the Compare button
            form.dispatchEvent(new Event('submit'));

        } catch (error) {
            console.error('Error:', error);
            alert('An error occurred during mock generation. Please try again.');
        } finally {
            generateMockBtn.classList.remove('loading');
            generateMockBtn.removeAttribute('disabled');
        }
    });

    // Handle Lightbox & Slider interactions
    const lightboxModal = document.getElementById('lightbox-modal');
    const lightboxClose = document.getElementById('lightbox-close');
    const lightboxContent = document.getElementById('lightbox-content');
    
    // Function to attach slider logic to a given slider container
    function setupSlider(sliderEl) {
        const handle = sliderEl.querySelector('.slider-handle');
        const overlay = sliderEl.querySelector('.slider-image-overlay');
        
        let isDragging = false;

        const onMove = (e) => {
            if (!isDragging) return;
            let rect = sliderEl.getBoundingClientRect();
            let x = (e.clientX || e.touches[0].clientX) - rect.left;
            
            // Constrain
            x = Math.max(0, Math.min(x, rect.width));
            
            let percentage = (x / rect.width) * 100;
            handle.style.left = percentage + '%';
            overlay.style.clipPath = `polygon(0 0, ${percentage}% 0, ${percentage}% 100%, 0 100%)`;
        };

        handle.addEventListener('mousedown', () => { isDragging = true; });
        handle.addEventListener('touchstart', () => { isDragging = true; });
        
        window.addEventListener('mouseup', () => { isDragging = false; });
        window.addEventListener('touchend', () => { isDragging = false; });
        
        window.addEventListener('mousemove', onMove);
        window.addEventListener('touchmove', onMove, { passive: true });
    }

    // Attach to the main dashboard slider
    const mainSlider = document.getElementById('original-slider');
    setupSlider(mainSlider);

    // Lightbox logic
    const openLightbox = (contentNode) => {
        lightboxContent.innerHTML = '';
        const clone = contentNode.cloneNode(true);
        // If it's a slider, re-attach events to the clone
        if (clone.classList.contains('image-slider-wrapper')) {
            clone.id = 'lightbox-slider';
            setupSlider(clone);
        }
        
        lightboxContent.appendChild(clone);
        lightboxModal.classList.remove('hidden');
    };

    lightboxClose.addEventListener('click', () => {
        lightboxModal.classList.add('hidden');
    });

    // Close on background click
    lightboxModal.addEventListener('click', (e) => {
        if (e.target === lightboxModal || e.target === lightboxContent) {
            lightboxModal.classList.add('hidden');
        }
    });

    // Attach click listeners to result cards for lightbox
    document.getElementById('pixelmatch-card').addEventListener('click', function(e) {
        openLightbox(this.querySelector('img'));
    });
    
    if (document.getElementById('hybrid-card')) {
        document.getElementById('hybrid-card').addEventListener('click', function(e) {
            openLightbox(this.querySelector('img'));
        });
    }
    
    document.getElementById('gmsm-card').addEventListener('click', function(e) {
        openLightbox(this.querySelector('img'));
    });

    document.getElementById('ssim-card').addEventListener('click', function(e) {
        openLightbox(this.querySelector('img'));
    });

    mainSlider.addEventListener('click', function(e) {
        // Prevent opening if they are dragging the handle
        if (e.target.closest('.slider-handle')) return;
        openLightbox(this);
    });

    // Auto-load test from dashboard if 'test' param is present
    const urlParams = new URLSearchParams(window.location.search);
    const testId = urlParams.get('test');
    const isEarlyExit = urlParams.get('early_exit') === 'true';
    
    if (testId && baselineInput && currentInput) {
        if (document.getElementById('earlyExit')) {
            document.getElementById('earlyExit').checked = isEarlyExit;
        }
        (async () => {
            try {
                const baseRes = await fetch(`/test-artifacts/${testId}_baseline.png`);
                const currRes = await fetch(`/test-artifacts/${testId}_current.png`);
                
                if (!baseRes.ok || !currRes.ok) throw new Error("Artifacts not found. Please run the test suite first.");
                
                const baseBlob = await baseRes.blob();
                const currBlob = await currRes.blob();
                
                const baseFile = new File([baseBlob], `${testId}_baseline.png`, { type: "image/png" });
                const currFile = new File([currBlob], `${testId}_current.png`, { type: "image/png" });
                
                const dtBase = new DataTransfer();
                dtBase.items.add(baseFile);
                baselineInput.files = dtBase.files;
                
                const dtCurr = new DataTransfer();
                dtCurr.items.add(currFile);
                currentInput.files = dtCurr.files;
                
                baselineInput.dispatchEvent(new Event('change'));
                currentInput.dispatchEvent(new Event('change'));
                
                // Clean up the URL
                window.history.replaceState({}, document.title, "/");
                
                // Submit form automatically
                form.dispatchEvent(new Event('submit'));
                
            } catch (err) {
                console.error("Failed to auto-load test images:", err);
                alert("Could not load test images. Did you run the Test Suite recently?");
            }
        })();
    }

});

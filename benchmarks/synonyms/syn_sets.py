# Field synonyms per request, as a synonym table might hold them. Written after
# seeing the misses, so the result is an upper bound. No dataset or film names.
SYN = {
 "qf13_natural_images_visual_cortex": ("functional_mri", "photograph | (naturalistic <-> image) | (natural <-> scene) | (scene <-> image) | (object <-> image) | imagenet | coco | floc | (category <-> localizer)"),
 "qf17_language_fmri_and_dti": ("functional_mri+diffusion_mri", "reading | rhyming | (speech <-> production) | semantic | lexical | narrative | vocabulary | verbal | story"),
 "qp06_language_50_healthy_adults_descriptor": ("", "reading | rhyming | (speech <-> production) | semantic | lexical | narrative | vocabulary | verbal | story"),
 "qf19_videos_people_talking": ("functional_mri", "movie | film | (tv <-> episode) | (tv <-> series) | sitcom | drama | dialogue | conversation | (naturalistic <-> viewing)"),
 "qf29_simple_visual_task_20_subjects": ("functional_mri", "gabor | checkerboard | retinotopy | retinotopic | grating | (oriented <-> stimuli)"),
 "qf30_fmri_emotional_state": ("functional_mri", "affect | affective | mood | (fear <-> conditioning) | valence | arousal | (emotion <-> regulation) | (emotion <-> induction) | happiness"),
 "qf31_brain_networks_phenotype": ("", "connectome | (functional <-> connectivity) | (structural <-> connectivity) | connectomix | (xcp <-> d)"),
 "qf41_eeg_digitization": ("electroencephalography", "(electrode <-> positions) | (electrode <-> locations) | digitized | digitised | polhemus"),
 "qf43_eeg_emotion_like_deap": ("electroencephalography", "valence | arousal | affective | (emotion <-> induction) | (emotional <-> states)"),
 "qp07_isolated_words": ("functional_mri", "(single <-> word) | (single <-> words) | (lexical <-> decision) | (word <-> list) | pseudoword | nonword | (written <-> word) | (spoken <-> word)"),
 "qp11_memory_consolidation": ("functional_mri", "reactivation | replay | (offline <-> processing) | (post <-> learning) | (post <-> encoding) | (targeted <-> memory)"),
 "qp13_bci_paradigms": ("electroencephalography", "oddball | p300 | p3 | p3b | mmn | (mismatch <-> negativity) | erp | (steady <-> state) | flicker | kinaesthetic | kinesthetic"),
}

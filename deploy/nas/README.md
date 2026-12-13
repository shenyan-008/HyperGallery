<!-- PURPOSE: Explain the internal NAS bootstrap module retained inside the App image. -->
<!-- WHEN: Change fail-closed container startup validation. -->
<!-- MAINTAIN: Point public deployment users to the repository-root Gallery-App folder. -->
<!-- DO NOT: Add another Compose file or duplicate the public deployment surface here. -->
# Internal NAS Bootstrap

`nas_existing_data_bootstrap.py` is shipped inside the App image and validates an existing profile
before privilege drop. The only public deployment files live in the repository-root `Gallery-App/`
folder. Do not add a second Compose or environment template here.
